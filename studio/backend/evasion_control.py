"""闭环规避控制：自行车模型 + 执行器约束 + 滚动时域多候选优化。

为什么需要这个模块
------------------
`phase_zones.apply_evasion` 的旧实现是**开环**的：在起始帧 f0 用判据算出"需要多大减速度/
多少横移"，然后把整段轨迹一次性写成固定剖面。它有三个硬伤：

1. 没有车辆动力学：转向只平移中心、不改变航向（"蟹行"），OBB 朝向不变，碰撞判定失真；
2. 没有执行器约束：转向速率、执行延迟、横向加速度建立过程都没建模，算出来的动作实车做不出来；
3. 没有反馈：f0 的估计误差、对方的速度变化、制动建立过程的偏差，之后都无法修正。

本模块把"判据给需求"与"控制给指令"分开：
  - 判据（phase_zones）回答"还差多少、哪种机动可行"；
  - 控制器（本模块）在每一帧枚举候选机动，用**同一套车辆模型**向前 rollout，检查 OBB 碰撞、
    摩擦圆、转向速率与 jerk，选代价最小且可执行的动作，只执行第一步，下一帧重算（MPC）。
  - 因此"判据说能转开"与"控制器真的转开"用同一套物理口径，不会再出现"模型说可行、执行却撞"。

模型
----
运动学自行车（后轴参考点）：
    x' = v sinψ,  z' = v cosψ,  ψ' = v/L tanδ,  a_lat = v²/L tanδ
执行器：
    - 制动指令经 `actuator_delay_s` 后生效，按 `max_jerk_mps3` 建立；
    - 转向角按 `max_steer_rate_radps` 变化；
    - 纵向/横向用量受摩擦圆 (a/μg)² + (a_lat/μg)² ≤ 1 约束；
    - δ 由期望横向加速度反解并夹到摩擦圆剩余量内。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import phase_zones as P
import severity as _sev


# --------------------------------------------------------------------------- 基础几何/状态
def _pose(x: float, z: float, yaw: float, y: float = 0.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    m[0, 3], m[1, 3], m[2, 3] = float(x), float(y), float(z)
    return m


def _yaw_of(pose: np.ndarray) -> float:
    r = np.asarray(pose, dtype=np.float64)
    return math.atan2(float(r[0, 2]), float(r[2, 2]))


class _State:
    """一辆车的可执行状态（后轴参考点）。"""

    __slots__ = ("x", "z", "y", "yaw", "v", "a", "delta")

    def __init__(self, x, z, y, yaw, v, a=0.0, delta=0.0):
        self.x, self.z, self.y = float(x), float(z), float(y)
        self.yaw, self.v, self.a, self.delta = float(yaw), float(v), float(a), float(delta)

    def clone(self) -> "_State":
        return _State(self.x, self.z, self.y, self.yaw, self.v, self.a, self.delta)

    def pose(self) -> np.ndarray:
        return _pose(self.x, self.z, self.yaw, self.y)

    def lateral_accel(self, wheelbase: float) -> float:
        return self.v * self.v / max(1e-6, wheelbase) * math.tan(self.delta)


def _initial_state(tm, actor: int, f0: int, fps: float) -> _State:
    pose = tm.get_track_pose(int(actor), int(f0))
    if pose is None:
        raise ValueError("actor 在起始帧无位姿")
    pose = np.asarray(pose, dtype=np.float64)
    centers, vel, _ = P._motion_series(tm, int(actor), [int(f0), int(f0) + 1], fps)
    v = float(np.linalg.norm(vel.get(int(f0), np.zeros(3)))) if vel else 0.0
    if v <= 1e-3:
        # 单帧/静止：用相邻帧中心差兜底
        p1 = tm.get_track_pose(int(actor), int(f0) + 1)
        if p1 is not None:
            v = float(np.linalg.norm(np.asarray(p1, np.float64)[:3, 3] - pose[:3, 3])) * float(fps)
    return _State(pose[0, 3], pose[2, 3], pose[1, 3], _yaw_of(pose), max(0.0, v))


# --------------------------------------------------------------------------- 控制器
class ClosedLoopController:
    """滚动时域规避控制器。

    参数（均可从 `phase_zones` 的 params 覆盖）：
      horizon_s=1.5, control_dt=1/fps, actuator_delay_s=0.15,
      max_steer_rate_radps=0.45, max_jerk_mps3=8.0, wheelbase_m=2.7,
      prediction="cv"|"oracle", safety_radius_m=4.0
    """

    def __init__(self, tm, actor: int, others: List[int], frames: List[int], fps: float,
                 params: Dict[str, Any], action: str = "auto",
                 steer_lateral_m: Optional[float] = None,
                 horizon_s: float = 1.5, prediction: str = "cv",
                 stage: Optional[str] = None, binding: Optional[str] = None, **kw):
        self.tm, self.actor = tm, int(actor)
        self.others = [int(o) for o in others if int(o) != self.actor]
        self.frames = [int(f) for f in frames]
        self.fps = float(fps)
        self.params = dict(params)
        self.action = str(action)
        self.stage = stage
        self.binding = binding
        self.steer_lateral_m = steer_lateral_m
        self.horizon_s = float(horizon_s)
        self.dt = 1.0 / self.fps
        self.prediction = str(prediction)
        self.act_delay = float(kw.get("actuator_delay_s", self.params.get("actuator_delay_s", 0.10)))
        # 与判据同口径：判据的 a_long 假设"反应 t_r 后才开始制动"；控制器不能提前 0.7 s 动作，
        # 否则会出现"判据说 occurrence、控制却避开"的自相矛盾。执行延迟取 max(执行器, t_r)。
        self.act_delay = max(self.act_delay, 0.10)
        # 注意：t_reaction_s 是“预警到驾驶员开始反应”的时间，不是执行器延迟。
        # 规避控制器从当前帧开始执行，只应承担制动/转向执行器延迟（0.1–0.2 s）；
        # 若把 t_r=0.7 再叠加到每一步，20 m/s 下 0.7 s 就吃掉 14 m 间距，必然“永远失败”。
        self.max_steer_rate = float(kw.get("max_steer_rate_radps", self.params.get("max_steer_rate_radps", 0.45)))
        self.max_jerk = float(kw.get("max_jerk_mps3", self.params.get("brake_buildup_jerk_mps3",
                                                                    self.params.get("max_jerk_mps3", 20.0))))
        self.wheelbase = float(kw.get("wheelbase_m", self.params.get("wheelbase_m", 2.7)))
        self.safety_radius = float(kw.get("safety_radius_m", self.params.get("safety_radius_m", 4.0)))
        self.steer_penalty = float(kw.get("steer_penalty", self.params.get("steer_penalty", 0.30)))
        self.dims = P._canon_dims(P._dims(tm, self.actor))
        p_actor = P._pair_params(P._prepare_params(self.params), self.dims)
        self.cap_brake = float(p_actor["cap_brake_mps2"])
        self.mu_g = float(p_actor["mu_g_mps2"])
        self.cap_lat = float(p_actor["cap_lat_mps2"])
        # 观测到的其它车状态（当前帧），用于 CV 预测
        self._other_state = {}
        for o in self.others:
            pose = tm.get_track_pose(o, self.frames[0])
            if pose is None:
                continue
            pose = np.asarray(pose, dtype=np.float64)
            _, vel, _ = P._motion_series(tm, o, [self.frames[0], self.frames[0] + 1], self.fps)
            v = np.asarray(vel.get(self.frames[0], np.zeros(3)), dtype=np.float64)
            self._other_state[o] = {"x": pose[0, 3], "z": pose[2, 3], "y": pose[1, 3],
                                    "yaw": _yaw_of(pose), "v": v,
                                    "dims": P._canon_dims(P._dims(tm, o))}
        self.trace: List[Dict[str, Any]] = []
        self.state = _initial_state(tm, self.actor, self.frames[0], self.fps)
        self.delay_steps = max(0, int(round(self.act_delay * self.fps)))
        self.cmd_queue: List[Dict[str, Any]] = []
        self.urgency_s: Optional[float] = None
        self._horizon_now: float = float(horizon_s)

    # ---- 观测/预测
    def _update_other(self, o: int, f: int):
        pose = self.tm.get_track_pose(o, int(f))
        if pose is None:
            return
        pose = np.asarray(pose, dtype=np.float64)
        _, vel, _ = P._motion_series(self.tm, o, [int(f), int(f) + 1], self.fps)
        v = np.asarray(vel.get(int(f), np.zeros(3)), dtype=np.float64)
        self._other_state[o] = {"x": pose[0, 3], "z": pose[2, 3], "y": pose[1, 3],
                                "yaw": _yaw_of(pose), "v": v,
                                "dims": self._other_state.get(o, {}).get(
                                    "dims", P._canon_dims(P._dims(self.tm, o)))}

    def _predict_other_pose(self, o: int, f0: int, tau: float) -> Optional[np.ndarray]:
        if self.prediction == "oracle":
            f = int(round(f0 + tau * self.fps))
            p = self.tm.get_track_pose(o, f)
            if p is not None:
                return np.asarray(p, dtype=np.float64)
        st = self._other_state.get(o)
        if st is None:
            return None
        v = st["v"]
        x = st["x"] + float(v[0]) * tau
        z = st["z"] + float(v[2]) * tau
        return _pose(x, z, st["yaw"], st["y"])

    # ---- 候选动作
    def _candidates(self) -> List[Dict[str, Any]]:
        cap_b, cap_l = self.cap_brake, self.cap_lat
        # 当前帧的“紧迫度”触发：即使 f0 判据是 safe，只要 TTC 已进入 2.5 s，
        # 就把 coast 从候选里去掉，避免控制器在长窗口里一直滑行到最后一刻。
        urgent = self.urgency_s is not None and self.urgency_s < 2.5
        very_urgent = self.urgency_s is not None and self.urgency_s < 1.2
        # 发生区（ICS）：判据已判定制动/转向/组合都不可解，控制只做"全力制动最小化 Δv"
        if self.stage == P.ZONE_OCCURRENCE or self.action == "brake":
            return [{"a_cmd": -cap_b, "lat_cmd": 0.0, "label": "brake_1.00"},
                    {"a_cmd": -0.8 * cap_b, "lat_cmd": 0.0, "label": "brake_0.80"}]
        if self.stage == P.ZONE_IMPACT or self.action == "none":
            return [{"a_cmd": 0.0, "lat_cmd": 0.0, "label": "none"}]
        # 与判据的 binding 对齐：判据说“制动可解”就优先在制动族里选，不要因为
        # rollout 的短时代价去选一个判据并未认证的转向动作。
        if self.binding == "brake" and self.stage in (P.ZONE_WARNING, P.ZONE_DANGER):
            if self.stage == P.ZONE_DANGER:
                # 从轻到重给五档；cost 里 effort 占 0.45，能在“避开”的前提下
                # 自动选最小减速度，避免一上来就 7.84 m/s² 的极限制动。
                base = [{"a_cmd": -f * cap_b, "lat_cmd": 0.0, "label": "brake_%.2f" % f}
                        for f in (0.45, 0.60, 0.75, 0.90, 1.00)]
            else:
                base = [{"a_cmd": -f * cap_b, "lat_cmd": 0.0, "label": "brake_%.2f" % f}
                        for f in (0.25, 0.40, 0.55, 0.70, 0.85, 1.00)]
            # 即使判据说“制动可解”，也把轻转向作为“更平稳”的备选：
            # 乘客舒适性通常优于 7–8 m/s² 的全力制动；cost 里的 steer_penalty
            # 和横向风险会阻止它在不安全时被选中。
            for sgn in (-1.0, 1.0):
                for f in (0.45, 0.70):
                    base.append({"a_cmd": 0.0, "lat_cmd": sgn * f * cap_l,
                                 "label": "steer_%s%.2f" % ("L" if sgn < 0 else "R", f)})
                    base.append({"a_cmd": -0.35 * cap_b, "lat_cmd": sgn * 0.6 * cap_l,
                                 "label": "combo_%s%.2f" % ("L" if sgn < 0 else "R", f)})
            return base
        if self.binding == "steer" and self.stage in (P.ZONE_WARNING, P.ZONE_DANGER):
            return [{"a_cmd": 0.0, "lat_cmd": s * f * cap_l,
                     "label": "steer_%s%.2f" % ("L" if s < 0 else "R", f)}
                    for s in (-1.0, 1.0) for f in ((0.8, 1.0) if self.stage == P.ZONE_DANGER else (0.45, 0.8))]
        cands: List[Dict[str, Any]] = [{"a_cmd": 0.0, "lat_cmd": 0.0, "label": "coast"}]
        if urgent and self.action == "auto":
            # 去掉 coast；非常紧迫时再砍掉低强度制动/转向，直接给“全力”候选
            cands = []
        if self.action in ("auto", "brake", "combo"):
            for frac in ((1.0,) if very_urgent else (0.65, 1.0)):
                cands.append({"a_cmd": -frac * cap_b, "lat_cmd": 0.0, "label": "brake_%.2f" % frac})
        if self.action in ("auto", "steer", "combo"):
            for sgn in (-1.0, 1.0):
                for frac in ((0.8, 1.0) if not very_urgent else (1.0,)):
                    cands.append({"a_cmd": 0.0, "lat_cmd": sgn * frac * cap_l,
                                  "label": "steer_%s%.2f" % ("L" if sgn < 0 else "R", frac)})
                if self.action in ("auto", "combo") and not very_urgent:
                    for frac in (0.45, 0.7):
                        cands.append({"a_cmd": -frac * cap_b, "lat_cmd": sgn * 0.8 * cap_l,
                                      "label": "combo_%s%.2f" % ("L" if sgn < 0 else "R", frac)})
        if self.action == "none":
            return [{"a_cmd": 0.0, "lat_cmd": 0.0, "label": "none"}]
        return cands

    # ---- rollout
    def _rollout(self, st0: _State, cand: Dict[str, Any], f0: int) -> Dict[str, Any]:
        s = st0.clone()
        steps = max(1, int(round(float(self._horizon_now) * self.fps)))
        collided = False
        t_coll = None
        sev_max = 0.0          # 本次候选预测碰撞里最严重的伤害（焦耳，reduced-mass 口径）
        min_d = float("inf")
        max_lat = 0.0
        max_jerk = 0.0
        prev_a = s.a
        prev_delta = s.delta
        traj = []
        for k in range(steps):
            t = (k + 1) * self.dt
            # 执行延迟：延迟期内维持上一时刻的 a/delta
            if t <= self.act_delay:
                a_target, delta_target = s.a, s.delta
            else:
                a_target = max(-self.cap_brake, min(0.0, float(cand["a_cmd"])))
                # 横向期望 → 转向角（按当前速度），再夹到摩擦圆剩余量
                lat_avail = math.sqrt(max(0.0, self.mu_g ** 2 - a_target ** 2)) * 0.98
                lat_des = max(-lat_avail, min(lat_avail, float(cand.get("lat_cmd", 0.0))))
                if s.v > 0.6:
                    delta_target = math.atan(lat_des * self.wheelbase / (s.v * s.v))
                else:
                    delta_target = 0.0
            # 纵向 jerk 限制
            da = max(-self.max_jerk * self.dt, min(self.max_jerk * self.dt, a_target - s.a))
            s.a += da
            max_jerk = max(max_jerk, abs(da) / self.dt)
            s.v = max(0.0, s.v + s.a * self.dt)
            # 转向速率限制
            dd = max(-self.max_steer_rate * self.dt,
                     min(self.max_steer_rate * self.dt, delta_target - s.delta))
            s.delta += dd
            # 摩擦圆：转向角对应的横向加速度不得超过剩余附着
            lat_now = s.v * s.v / self.wheelbase * math.tan(s.delta)
            lat_lim = math.sqrt(max(0.0, self.mu_g ** 2 - s.a ** 2)) * 0.98
            if abs(lat_now) > lat_lim and s.v > 0.6:
                s.delta = math.atan(math.copysign(lat_lim, lat_now) * self.wheelbase / (s.v * s.v))
                lat_now = s.v * s.v / self.wheelbase * math.tan(s.delta)
            max_lat = max(max_lat, abs(lat_now))
            yaw_rate = s.v / self.wheelbase * math.tan(s.delta)
            s.yaw += yaw_rate * self.dt
            s.x += s.v * math.sin(s.yaw) * self.dt
            s.z += s.v * math.cos(s.yaw) * self.dt
            pose = s.pose()
            traj.append(pose)
            for o in self.others:
                if o not in self._other_state:
                    continue
                pb = self._predict_other_pose(o, f0, t)
                if pb is None:
                    continue
                d = float(np.linalg.norm(pose[:3, 3] - pb[:3, 3]))
                min_d = min(min_d, d)
                # 0.6 m 安全余量：模型预测“擦边 0.1 m”在实际轨迹上经常真的撞上；
                # 给 OBB 加余量后，0.25 档会被判碰撞，自动升级到能留出净空的档位。
                _da = [self.dims[0] + 0.6, self.dims[1], self.dims[2] + 0.6]
                _db = [self._other_state[o]["dims"][0] + 0.6,
                       self._other_state[o]["dims"][1],
                       self._other_state[o]["dims"][2] + 0.6]
                if not collided and P._contact(pose, _da, pb, _db):
                    collided, t_coll = True, t
                    # 记下这次碰撞的**伤害量级**：两害权衡时要按伤害比较，
                    # 不能只看"撞不撞"（撞行人与被追尾不是一个量级）。
                    try:
                        _ma = _sev.mass_of(self.dims)
                        _mo = _sev.mass_of(self._other_state[o]["dims"],
                                           self._other_state[o].get("cls"))
                        _vb = np.array([self._other_state[o]["vx"], 0.0,
                                        self._other_state[o]["vz"]], dtype=np.float64)
                        _va = np.array([s_.v * math.sin(s_.yaw), 0.0,
                                        s_.v * math.cos(s_.yaw)], dtype=np.float64)
                        sev_max = max(sev_max, _sev.collision_energy(
                            float(np.linalg.norm(_va - _vb)), _ma, _mo))
                    except Exception:  # noqa: BLE001
                        pass
            prev_a, prev_delta = s.a, s.delta
        # 代价：碰撞 >> 风险 > 努力/舒适
        if collided:
            # **符号**：t_coll 是"预测碰撞发生的时刻"，越晚撞越好，所以代价要随 t_coll **下降**。
            # 原实现写的是 +100*t_coll，等于惩罚"活得更久"，会让优化器偏向**更早**发生碰撞的
            # 候选——实测表现就是"为了躲前面，早早刹进后车"。改成负号。
            # 同级碰撞之间按**伤害**比较：1e5·(E/REF) 让"撞行人"远贵于"被追尾"，
            # 同时保留 -100·t_coll（越晚撞越好）。REF=50 kJ 约等于 1.5 t 车 30 km/h 对撞。
            cost = 1.0e6 - 100.0 * float(t_coll or 0.0) \
                + 1.0e5 * min(1.0, float(sev_max) / 5.0e4)
        else:
            risk = max(0.0, (self.safety_radius - min_d) / max(0.5, self.safety_radius))
            effort = (abs(cand["a_cmd"]) / max(1e-3, self.cap_brake)) ** 2 \
                + (abs(cand.get("lat_cmd", 0.0)) / max(1e-3, self.cap_lat)) ** 2
            comfort = (max_jerk / max(1e-3, self.max_jerk)) ** 2 + (max_lat / max(1e-3, self.cap_lat)) ** 2
            # 转向后横向偏离越大，换道风险越高（制动优先的工程偏好）
            dev = abs(s.x - st0.x) / 3.5 if abs(s.yaw - st0.yaw) > 1e-3 else 0.0
            # 制动优先：转向/组合要额外承担"进入相邻车道"的风险，只有明显更省力才选
            label = str(cand.get("label", ""))
            prefer = self.steer_penalty if label.startswith("steer") else (
                self.steer_penalty * 0.6 if label.startswith("combo") else 0.0)
            cost = 3.0 * risk + 0.45 * effort + 0.25 * comfort + 0.15 * dev + prefer
        return {"cost": float(cost), "collided": bool(collided), "t_coll": t_coll,
                "min_d": float(min_d), "max_lat": float(max_lat), "max_jerk": float(max_jerk),
                "state": s, "traj": traj}

    # ---- 主循环
    def _compute_urgency(self) -> Optional[float]:
        """当前帧到最近对方的“中心距/闭合速度”粗估 TTC（扣 5 m 车体）。"""
        best = None
        actor_v = np.array([self.state.v * math.sin(self.state.yaw), 0.0,
                            self.state.v * math.cos(self.state.yaw)], dtype=np.float64)
        for o in self.others:
            st = self._other_state.get(o)
            if not st:
                continue
            dx = float(st["x"] - self.state.x)
            dz = float(st["z"] - self.state.z)
            d = math.hypot(dx, dz)
            if d < 1e-3:
                return 0.0
            u = np.array([dx / d, 0.0, dz / d], dtype=np.float64)
            closing = float(np.dot(actor_v - st["v"], u))
            if closing <= 0.5:
                continue
            ttc = max(0.0, (d - 5.0) / closing)
            best = ttc if best is None else min(best, ttc)
        return best

    def run(self) -> Dict[str, Any]:
        frames = self.frames
        f0 = frames[0]
        self._update_other_all(f0)
        collided_any = False
        min_d_all = float("inf")
        max_a, max_lat, max_jerk = 0.0, 0.0, 0.0
        for i, f in enumerate(frames):
            if i > 0:
                self._update_other_all(f)
            self.urgency_s = self._compute_urgency()
            # 时域随紧迫度自适应：TTC 2.4 s 时用 2 s 时域会“看不见”制动仍会撞，
            # 于是先选制动、等进入 2 s 再改转向，已经来不及。取 max(基础时域, TTC+0.8)。
            self._horizon_now = min(4.0, max(float(self.horizon_s),
                                             (float(self.urgency_s) + 0.8) if self.urgency_s is not None
                                             else float(self.horizon_s)))
            cands = self._candidates()
            best = None
            for c in cands:
                r = self._rollout(self.state, c, f)
                if best is None or r["cost"] < best[0]["cost"]:
                    best = (r, c)
            r, c = best
            # 执行延迟：把本次选择入队，执行 delay_steps 帧之前选的动作
            self.cmd_queue.append(c)
            if len(self.cmd_queue) > self.delay_steps:
                active = self.cmd_queue.pop(0)
            else:
                active = {"a_cmd": 0.0, "lat_cmd": 0.0, "label": "delay"}
            nxt = self._apply_step(self.state, active)
            self.state = nxt
            pose = self.state.pose()
            P._local_write_pose(self.tm, self.actor, f, pose)
            collided_any = collided_any or bool(r["collided"])
            min_d_all = min(min_d_all, float(r["min_d"]))
            max_a = max(max_a, abs(self.state.a))
            max_lat = max(max_lat, abs(self.state.lateral_accel(self.wheelbase)))
            max_jerk = max(max_jerk, float(r["max_jerk"]))
            self.trace.append({"frame": int(f), "label": c["label"],
                               "a_cmd": round(float(c["a_cmd"]), 3),
                               "lat_cmd": round(float(c.get("lat_cmd", 0.0)), 3),
                               "exec_label": active.get("label", "delay"),
                               "a": round(self.state.a, 3), "v": round(self.state.v, 3),
                               "delta": round(self.state.delta, 4),
                               "min_d": round(float(r["min_d"]), 3),
                               "pred_collision": bool(r["collided"]),
                               "cost": round(float(r["cost"]), 3)})
        return {"trace": self.trace, "pred_collided_any": collided_any,
                "min_pred_distance": min_d_all, "max_decel": max_a,
                "max_lat_accel": max_lat, "max_jerk": max_jerk,
                "final_state": {"x": self.state.x, "z": self.state.z,
                                "yaw": self.state.yaw, "v": self.state.v}}

    def _update_other_all(self, f: int):
        for o in self.others:
            self._update_other(o, f)

    def _apply_step(self, st: _State, cand: Dict[str, Any]) -> _State:
        """把候选动作执行一个控制周期（与 rollout 在延迟期之后的第一步同口径）。"""
        s = st.clone()
        a_target = max(-self.cap_brake, min(0.0, float(cand["a_cmd"])))
        lat_avail = math.sqrt(max(0.0, self.mu_g ** 2 - a_target ** 2)) * 0.98
        lat_des = max(-lat_avail, min(lat_avail, float(cand.get("lat_cmd", 0.0))))
        delta_target = math.atan(lat_des * self.wheelbase / (s.v * s.v)) if s.v > 0.6 else 0.0
        da = max(-self.max_jerk * self.dt, min(self.max_jerk * self.dt, a_target - s.a))
        s.a += da
        s.v = max(0.0, s.v + s.a * self.dt)
        dd = max(-self.max_steer_rate * self.dt,
                 min(self.max_steer_rate * self.dt, delta_target - s.delta))
        s.delta += dd
        yaw_rate = s.v / self.wheelbase * math.tan(s.delta)
        s.yaw += yaw_rate * self.dt
        s.x += s.v * math.sin(s.yaw) * self.dt
        s.z += s.v * math.cos(s.yaw) * self.dt
        return s


# --------------------------------------------------------------------------- 对外接口
def apply_closed_loop(tm, actor: int, others: List[int], frames: List[int], fps: float,
                      params: Optional[Dict[str, Any]] = None, action: str = "auto",
                      steer_lateral_m: Optional[float] = None, safety_factor: float = 1.15,
                      steer_penalty: float = 0.15, horizon_s: float = 2.0,
                      prediction: str = "oracle", occlusion: Optional[Dict[int, int]] = None,
                      **kwargs) -> Dict[str, Any]:
    """闭环规避：逐帧重算动作、写回完整位姿，返回与 `apply_evasion` 兼容的结果。

    额外字段：`controller="closed_loop"`、`trace`（逐帧动作/预测）、`metrics`
    （最大减速度/横向加速度/jerk、最小预测距离、预测碰撞）。
    """
    frames = [int(f) for f in frames]
    actor = int(actor)
    others = [int(o) for o in others if int(o) != actor]
    _user_params = dict(params or {})
    params = P._prepare_params(params)
    # 与 apply_evasion 同口径：预测时域不超过评估窗口
    frames = [int(f) for f in frames]
    _window_s = max(0.5, (frames[-1] - frames[0]) / float(fps))
    params["horizon_s"] = min(float(params.get("horizon_s", 4.0)), _window_s)
    # 闭环控制器按真实转向剖面判可行性；否则会出现"判据说能转、控制器转不动"的自相矛盾
    if "lateral_profile" not in _user_params:
        params["lateral_profile"] = "smoothstep"
    f0 = frames[0]

    # ---- 动作前：f0 的相态 + 碰撞基线
    _occ = dict(occlusion or {})
    before = P.compute_phase_timeline(tm, actor, others, frames, fps, params=params,
                                      occlusion=_occ)
    tl = before.get("timeline") or []
    first = tl[0] if tl else {}
    before_zone = first.get("zone", P.ZONE_SAFE)
    before_binding = first.get("binding")
    worst_other = first.get("other")
    if worst_other is None:
        # f0 无冲突时，找窗口内确实会相撞的对方，保证 before_collides 有意义
        for o in others:
            if P._pair_collides_extended(tm, actor, o, frames, fps):
                worst_other = o
                break
    if worst_other is None and others:
        worst_other = others[0]
    before_collides = bool(P._pair_collides_extended(tm, actor, worst_other, frames, fps)) if worst_other is not None else False
    # f0 判据可能因预测时域边界判 safe，但窗口内确实会撞：强制按“制动可解”的危险区处理，
    # 否则控制器会滑行到最后一刻才动作（前端表现为“规避永远失败”）。
    if before_collides and before_zone == P.ZONE_SAFE:
        # 先按预警区尝试平滑制动（0.25–0.85 cap）；只有平滑候选都失败才兜底全力制动。
        before_zone, before_binding = P.ZONE_WARNING, "brake"

    # 当前帧安全且窗口内不会相撞：不制造动作（避免"安全场景也去转向"的假动作）
    if before_zone == P.ZONE_SAFE and not before_collides:
        return {"ok": True, "actor": actor, "action": "none",
                "maneuver": {"type": "none"}, "plan": {"zone": before_zone, "chosen": "none",
                "controller": "closed_loop", "conflict_before": False},
                "before_zone": before_zone, "after_zone": P.ZONE_SAFE,
                "after_worst_zone": P.ZONE_SAFE, "before_binding": before_binding,
                "after_binding": None, "after_worst_frame": None,
                "before_collides": False, "after_collides": False,
                "avoided": False, "crash_avoided": False, "near_miss_improved": False,
                "mitigated": False, "conflict_before": False,
                "story": "当前帧安全且窗口内无碰撞，不做规避动作。", "trace": [],
                "metrics": {"max_decel": 0.0, "max_lat_accel": 0.0, "max_jerk": 0.0,
                            "min_pred_distance": None, "pred_collided_any": False}}

    ctrl = ClosedLoopController(tm, actor, others, frames, fps, params, action=action,
                                steer_lateral_m=steer_lateral_m, horizon_s=horizon_s,
                                prediction=prediction, stage=before_zone,
                                binding=before_binding, **kwargs)
    init_state = ctrl.state.clone()
    # 留一份“闭环动作后”的快照：若闭环候选仍撞，可回退并改用全力制动兜底。
    try:
        tm.push_history()
        _pre_snap = tm._snapshot()
    except Exception:  # noqa: BLE001
        _pre_snap = None
    run = ctrl.run()
    try:
        _closed_snap = tm._snapshot()
    except Exception:  # noqa: BLE001
        _closed_snap = None

    # ---- 动作后：最终状态 + 窗口内残余最严重区域（跳过 f0，动作尚未产生位移）
    after = P.compute_phase_timeline(tm, actor, others, frames, fps, params=params,
                                     occlusion=_occ)
    after_zone = P.ZONE_SAFE
    after_worst_zone = P.ZONE_SAFE
    after_binding = None
    after_frame = None
    after_tl = after.get("timeline") or []
    if after_tl:
        after_zone = after_tl[-1]["zone"]
        after_binding = after_tl[-1].get("binding")
        after_frame = after_tl[-1]["frame"]
    for e in after_tl:
        if int(e["frame"]) <= int(f0):
            continue
        if P._ZONE_ORDER.get(e["zone"], 0) > P._ZONE_ORDER.get(after_worst_zone, 0):
            after_worst_zone = e["zone"]
    after_collides = bool(P._pair_collides_extended(tm, actor, worst_other, frames, fps)) if worst_other is not None else False
    if after_collides:
        after_zone, after_worst_zone = P.ZONE_IMPACT, P.ZONE_IMPACT
    if before_collides and after_collides:
        # 兜底：闭环的平滑候选都没避开时，退回“从 f0 开始的全力制动”。
        # 只在必要时用，保证闭环不会比开环更差；执行器延迟仍按 0.1 s。
        try:
            if _pre_snap is not None:
                tm._restore(_pre_snap)
            _fb_params = dict(params)
            _fb_params["t_reaction_s"] = min(0.2, float(params.get("t_reaction_s", 0.7)))
            _fb = P.apply_evasion(tm, actor, others, frames, fps, params=_fb_params,
                                  action="auto", controller="open_loop")
            if _fb.get("ok") and _fb.get("avoided"):
                _fb["controller"] = "closed_loop_fallback"
                _fb["closed_trace"] = run["trace"]
                _fb["closed_metrics"] = {"max_decel": run["max_decel"],
                                         "max_lat_accel": run["max_lat_accel"],
                                         "max_jerk": run["max_jerk"],
                                         "min_pred_distance": run["min_pred_distance"]}
                _fb["story"] = "闭环平滑候选失败 → 开环机动兜底：" + str(_fb.get("story", ""))
                return _fb
        except Exception:  # noqa: BLE001
            pass
        # 兜底也失败：恢复闭环结果，至少保留“最小化损失”的轨迹
        if _closed_snap is not None:
            try:
                tm._restore(_closed_snap)
            except Exception:  # noqa: BLE001
                pass

    crash_avoided = bool(before_collides and not after_collides)
    near_miss_improved = bool(
        not before_collides and P._ZONE_ORDER.get(after_worst_zone, 0) < P._ZONE_ORDER.get(before_zone, 0))
    mitigated = bool(before_collides and after_collides and before_zone == P.ZONE_OCCURRENCE)

    # ---- 兼容字段：按执行过的动作计数，避免"最后一帧是 coast"把主机动判成 none
    counts = {"brake": 0, "steer": 0, "combo": 0, "coast": 0, "none": 0}
    for t in run["trace"]:
        lab = str(t.get("exec_label") or t.get("label") or "coast")
        key = "combo" if lab.startswith("combo") else (
            "steer" if lab.startswith("steer") else (
                "brake" if lab.startswith("brake") else "coast"))
        counts[key] += 1
    chosen = max(("brake", "steer", "combo"), key=lambda k: counts[k]) if max(counts.values()) > 0 else "none"
    if counts[chosen] == 0 or counts["coast"] == len(run["trace"]):
        chosen = "none"
    lat_off = abs(float(np.dot(
        np.array([ctrl.state.x - init_state.x, ctrl.state.z - init_state.z]),
        np.array([math.cos(init_state.yaw), -math.sin(init_state.yaw)]))))
    maneuver = {"type": chosen}
    if chosen == "brake":
        maneuver["decel_mps2"] = round(float(run["max_decel"]), 3)
    elif chosen == "steer":
        maneuver["lateral_m"] = round(lat_off, 3)
        maneuver["dur_s"] = round(len(frames) / float(fps), 3)
    elif chosen == "combo":
        maneuver["decel_mps2"] = round(float(run["max_decel"]), 3)
        maneuver["lateral_m"] = round(lat_off, 3)
        maneuver["dur_s"] = round(len(frames) / float(fps), 3)

    zl = {P.ZONE_SAFE: "安全", P.ZONE_WARNING: "预警", P.ZONE_DANGER: "危险",
          P.ZONE_OCCURRENCE: "发生", P.ZONE_IMPACT: "撞击"}
    if chosen == "none":
        outcome = "无需规避（%s 阶段）" % zl.get(before_zone, before_zone)
    elif crash_avoided:
        outcome = "规避成功（闭环，窗口内不再相撞）"
    elif before_zone == P.ZONE_OCCURRENCE and after_collides:
        outcome = "已最小化损失（发生区不可避免，只能降低 Δv）"
    elif before_collides and after_collides:
        outcome = "未规避（闭环仍相撞）"
    elif near_miss_improved:
        outcome = "险情缓解（%s → %s）" % (zl.get(before_zone, before_zone), zl.get(after_zone, after_zone))
    else:
        outcome = "本无接触冲突"
    story = "闭环控制在【%s】阶段对 T%d 逐帧选动作：%s" % (
        zl.get(before_zone, before_zone), actor, outcome)

    plan = {
        "zone": before_zone, "binding": before_binding, "worst_other": worst_other,
        "a_brake_req_mps2": (first.get("factors") or {}).get("a_brake_mps2"),
        "a_lat_req_mps2": (first.get("factors") or {}).get("a_lat_mps2"),
        "lateral_clearance_m": (first.get("factors") or {}).get("lateral_clearance_m"),
        "ttc_s": (first.get("factors") or {}).get("ttc_s"),
        "margin_brake": (first.get("factors") or {}).get("margin_brake"),
        "margin_lat": (first.get("factors") or {}).get("margin_lat"),
        "chosen": chosen,
        "a_applied_mps2": round(float(run["max_decel"]), 3),
        "lateral_applied_m": maneuver.get("lateral_m"),
        "steer_dur_s": maneuver.get("dur_s"),
        "principle": "滚动时域：候选机动 rollout + 摩擦圆/转向速率/jerk 约束，取最小代价",
        "controller": "closed_loop",
        "horizon_s": float(horizon_s),
        "prediction": str(prediction),
        "actuator_delay_s": float(ctrl.act_delay),
        "conflict_before": bool(before_zone in (P.ZONE_WARNING, P.ZONE_DANGER, P.ZONE_OCCURRENCE)),
        "after_worst_frame": after_frame,
        "after_worst_zone": after_worst_zone,
    }
    return {"ok": True, "actor": actor, "action": chosen, "maneuver": maneuver,
            "plan": plan, "before_zone": before_zone, "after_zone": after_zone,
            "after_worst_zone": after_worst_zone,
            "before_binding": before_binding, "after_binding": after_binding,
            "after_worst_frame": after_frame,
            "before_collides": bool(before_collides), "after_collides": bool(after_collides),
            "avoided": crash_avoided, "crash_avoided": crash_avoided,
            "near_miss_improved": near_miss_improved, "mitigated": mitigated,
            "conflict_before": bool(before_zone in (P.ZONE_WARNING, P.ZONE_DANGER, P.ZONE_OCCURRENCE)),
            "story": story, "trace": run["trace"], "metrics": run}


def probe_from_frame(tm, actor: int, others: List[int], frames: List[int], fps: float,
                     start_frame: int, params: Optional[Dict[str, Any]] = None,
                     **kwargs) -> Dict[str, Any]:
    """从指定帧（如 LRP）开始做一次闭环规避，**结束后恢复 actor 原轨迹**。

    用途：验证"最晚反应点"是否真的可执行，而不是只由判据声明。
    """
    actor = int(actor)
    frames = [int(f) for f in frames if int(f) >= int(start_frame)]
    if not frames:
        return {"ok": False, "reason": "起始帧之后没有可用帧"}
    backup = {f: tm.get_track_pose(actor, f) for f in frames}
    try:
        res = apply_closed_loop(tm, actor, others, frames, fps, params=params, **kwargs)
    finally:
        for f, p in backup.items():
            if p is not None:
                P._local_write_pose(tm, actor, f, p)
    res["probe_start_frame"] = int(start_frame)
    return res


def find_executable_lrp(tm, actor: int, others: List[int], frames: List[int], fps: float,
                        params: Optional[Dict[str, Any]] = None, max_back: int = 8,
                        **kwargs) -> Dict[str, Any]:
    """从判据 LRP 往前找**最后一个闭环真能规避**的帧（executable LRP）。

    判据的 LRP 是 danger→occurrence 的分界；但受离散帧、执行延迟、制动建立影响，
    这个分界点未必真能规避。工程上可用的"最晚反应点"应当是最后一个 probe 成功的帧。
    返回 model_lrp / executable_lrp / tried 列表；不修改轨迹（probe 内部恢复）。
    """
    frames = [int(f) for f in frames]
    params = P._prepare_params(params)
    pa = P.compute_phase_timeline(tm, int(actor), list(others), frames, fps, params=params)
    model_lrp = (pa.get("summary") or {}).get("latest_reaction_frame")
    if model_lrp is None:
        return {"model_lrp": None, "executable_lrp": None, "ok": False, "tried": []}
    cand = [f for f in frames if f <= int(model_lrp)]
    # 末尾窗口不足 0.5 s 时，闭环 probe 的 horizon 会被压到 0.5 s 以内，
    # 得出的 "safe" 是"看不到未来"而不是"真能避开"——这种帧不能当 LRP 证据。
    min_future = max(2, int(round(0.5 * float(fps))))
    cand = [f for f in cand if (int(frames[-1]) - int(f)) >= min_future]
    if not cand:
        return {"model_lrp": int(model_lrp), "executable_lrp": None, "ok": False,
                "reason": "LRP 之后可用帧不足 %d 帧，闭环 probe 无意义" % min_future,
                "tried": []}
    cand = cand[-max(1, int(max_back)):]
    tried = []
    for f in reversed(cand):
        res = probe_from_frame(tm, int(actor), list(others), frames, fps, f,
                               params=params, **kwargs)
        tried.append({"frame": int(f), "before_zone": res.get("before_zone"),
                      "action": res.get("action"),
                      "crash_avoided": bool(res.get("crash_avoided"))})
        if res.get("crash_avoided"):
            return {"model_lrp": int(model_lrp), "executable_lrp": int(f),
                    "ok": True, "tried": tried,
                    "result": {"before_zone": res.get("before_zone"),
                               "action": res.get("action"),
                               "after_zone": res.get("after_zone")}}
    return {"model_lrp": int(model_lrp), "executable_lrp": None, "ok": False, "tried": tried}
