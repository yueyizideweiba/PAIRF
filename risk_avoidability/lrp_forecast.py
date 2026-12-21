"""LRP 预报：把「最晚反应点」从回溯标签变成可在线输出的分位数。

本模块只依赖 numpy，输入是一个 **姿态源**（TrackManager 或数据集 instance），
输出 `t_LRP` 的 p10/p50/p90、置信度与弃权标记。它是 KG 接入的物理先验层（M3a），
不负责图；图似然在 `kg_pipeline.py` 里融合。

约定（与 docs/multiphase_interaction_model.md / phase_zones.py 对齐）：
  * dims = [W, H, L]（宽、高、长）；
  * 世界坐标地面平面为 (x, z)，y 向上；
  * yaw 绕 +y，前向 = (sin(yaw), cos(yaw))；
  * a_req = 主体 A 在 t_r 内保持当前速度、之后沿速度方向以恒定减速度 a 制动，
    对方保持匀速时，避免 OBB 接触所需的最小 a；a=inf 表示能力内不可避免
    （数值截断 60 m/s²，保证 1/a_req 连续）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---- 阈值的单一来源（§I10.1）----
# 从前拿这三个数是本模块自己写死的，与 `phase_zones.PHASE_PARAMS_DEFAULT` 漂移过
# （8.0/3.0 vs 8.0/3.0 恰好一致过一阵，但 cap 还会被 μg 与车长分档压低）。
# 现在从判据模块注入；导入失败才回退到本模块的历史值，保证独立可用。
try:  # pragma: no cover - 依赖 phase_zones，导入失败时退回常量
    import phase_zones as _pz

    _DEFAULTS = _pz.PHASE_PARAMS_DEFAULT
except Exception:  # noqa: BLE001
    _DEFAULTS = {}

T_REACTION = float(_DEFAULTS.get("t_reaction_s", 0.7))
CAP_BRAKE = float(_DEFAULTS.get("a_emergency_mps2", 8.0))
A_COMFORT = float(_DEFAULTS.get("a_comfort_mps2", 3.0))
# 以下三个是**本模块自己的建模假设**，不是判据阈值，不从 params 注入：
# LRP 用 3 s 短时域做极点拟合（长时域的 a_req 曲线太平，极点外推发散）。
HORIZON = 3.0
DT = 0.1
A_MAX_NUM = 60.0
FPS_DEFAULT = 10.0


def param_sets(t_r: float = T_REACTION, cap: float = CAP_BRAKE,
               eps: float = 0.05, span: float = 0.2) -> Tuple[Tuple[float, float], ...]:
    """由 t_r / cap 派生三档（乐观/名义/保守），供分位数敏感性分析。

    原先写死 ((0.5, 8.5), (0.7, 8.0), (0.9, 6.5))；改成派生后，
    换车型或换路面（cap 变）时分位数区间会跟着变，而不是继续报一组对不上的数。
    """
    t0 = max(0.1, float(t_r))
    c0 = max(0.5, float(cap))
    return ((round(t0 - span, 3), round(c0 * 1.06, 3)),
            (round(t0, 3), round(c0, 3)),
            (round(t0 + span, 3), round(c0 * 0.81, 3)))


PARAM_SETS = param_sets()      # (t_r, cap)：乐观 / 名义 / 保守


# --------------------------------------------------------------------------- 姿态源
class PoseSource:
    """最小姿态源接口。key 可以是 track_id(int) 或 actor key(str)。"""

    fps: float = FPS_DEFAULT

    def keys(self) -> List[Any]:
        raise NotImplementedError

    def frames(self) -> List[int]:
        raise NotImplementedError

    def pose(self, key: Any, frame: int) -> Optional[np.ndarray]:
        raise NotImplementedError

    def dims(self, key: Any) -> Sequence[float]:
        raise NotImplementedError

    def first_contact(self) -> Optional[int]:
        return None

    def visibility(self, key: Any, frame: int) -> Optional[bool]:
        return None

    def has_collision(self) -> bool:
        return True


class DictSource(PoseSource):
    """从 cc_dataset_hq / kg_cc_dataset 的 instance.json 构造。"""

    def __init__(self, instance: Dict[str, Any]):
        self.inst = instance
        meta = instance.get("meta") or {}
        self.fps = float(meta.get("fps") or FPS_DEFAULT)
        self._keys: List[str] = []
        self._poses: Dict[str, Dict[int, np.ndarray]] = {}
        self._dims: Dict[str, List[float]] = {}
        self._vis: Dict[str, Dict[int, bool]] = {}
        for a in instance.get("actors") or []:
            k = a.get("key")
            if not k:
                continue
            self._keys.append(k)
            self._dims[k] = list(a.get("dims") or [2.0, 1.6, 4.5])
            poses: Dict[int, np.ndarray] = {}
            for fr in a.get("frames") or []:
                f = int(fr.get("frame", 0))
                p = fr.get("pose")
                if p is not None:
                    poses[f] = np.asarray(p, dtype=np.float64)
                else:
                    pos = fr.get("pos") or [0, 0, 0]
                    yaw = float(fr.get("yaw") or 0.0)
                    poses[f] = pose_from_xz_yaw(float(pos[0]), float(pos[2]), yaw)
            self._poses[k] = poses
        vis = (instance.get("labels") or {}).get("per_actor_visibility") or {}
        for k, seq in vis.items():
            self._vis[k] = {int(e["frame"]): bool(e.get("occluded", False))
                            for e in seq if "frame" in e}
        audit = instance.get("audit") or {}
        self._first_contact = audit.get("first_contact_frame")
        if self._first_contact is None:
            self._first_contact = meta.get("collision_frame")
        self._has_collision = bool(audit.get("contact_pairs")) or self._first_contact is not None

    def keys(self) -> List[str]:
        return list(self._keys)

    def frames(self) -> List[int]:
        fs = set()
        for k in self._keys:
            fs |= set(self._poses.get(k, {}).keys())
        return sorted(int(f) for f in fs)

    def pose(self, key: str, frame: int) -> Optional[np.ndarray]:
        return self._poses.get(key, {}).get(int(frame))

    def dims(self, key: str) -> Sequence[float]:
        return self._dims.get(key) or [2.0, 1.6, 4.5]

    def first_contact(self) -> Optional[int]:
        return None if self._first_contact is None else int(self._first_contact)

    def visibility(self, key: str, frame: int) -> Optional[bool]:
        return self._vis.get(key, {}).get(int(frame))

    def has_collision(self) -> bool:
        return self._has_collision


class TmSource(PoseSource):
    """从 TrackManager 构造；track_id 为 int。"""

    def __init__(self, tm, keys: Optional[Iterable[int]] = None, frames: Optional[Iterable[int]] = None):
        self.tm = tm
        self.fps = float(getattr(tm, "fps", FPS_DEFAULT) or FPS_DEFAULT)
        self._keys = [int(k) for k in (keys if keys is not None else
                                       list(getattr(tm, "track_to_frames", {}).keys())
                                       + list(getattr(tm, "synthetic_tracks", {}).keys()))]
        self._frames = sorted(int(f) for f in (frames if frames is not None else range(int(tm.num_frames))))
        self._first_contact = None

    def keys(self) -> List[int]:
        return list(self._keys)

    def frames(self) -> List[int]:
        return list(self._frames)

    def pose(self, key: int, frame: int) -> Optional[np.ndarray]:
        try:
            p = self.tm.get_track_pose(int(key), int(frame))
        except Exception:  # noqa: BLE001
            return None
        return None if p is None else np.asarray(p, dtype=np.float64)

    def dims(self, key: int) -> Sequence[float]:
        try:
            return self.tm.get_track_dimensions(int(key))
        except Exception:  # noqa: BLE001
            return [2.0, 1.6, 4.5]


# --------------------------------------------------------------------------- 几何
def pose_from_xz_yaw(x: float, z: float, yaw: float, y: float = 0.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.eye(4, dtype=np.float64)
    p[0, 0], p[0, 2] = c, s
    p[2, 0], p[2, 2] = -s, c
    p[0, 3], p[1, 3], p[2, 3] = float(x), float(y), float(z)
    return p


def yaw_of(pose: np.ndarray) -> float:
    return math.atan2(float(pose[0, 2]), float(pose[2, 2]))


@dataclass
class State:
    pos: np.ndarray      # (x,z)
    fwd: np.ndarray      # (x,z)
    lat: np.ndarray      # (x,z)
    hl: float            # 半长
    hw: float            # 半宽
    vel: np.ndarray      # (vx,vz)


def state_of(source: PoseSource, key: Any, frame: int, h: int = 1) -> Optional[State]:
    pose = source.pose(key, frame)
    if pose is None:
        return None
    yaw = yaw_of(pose)
    fwd = np.array([math.sin(yaw), math.cos(yaw)])
    lat = np.array([math.cos(yaw), -math.sin(yaw)])
    d = source.dims(key)
    hl = 0.5 * float(d[2]) if len(d) >= 3 else 2.25
    hw = 0.5 * float(d[0]) if len(d) >= 1 else 0.9
    fs = source.frames()
    if frame in fs:
        i = fs.index(frame)
        f0 = fs[max(0, i - h)]
        f1 = fs[min(len(fs) - 1, i + h)]
        p0, p1 = source.pose(key, f0), source.pose(key, f1)
        if p0 is not None and p1 is not None and f1 > f0:
            v = (p1[:3, 3] - p0[:3, 3])[[0, 2]] / ((f1 - f0) / source.fps)
        else:
            v = np.zeros(2)
    else:
        v = np.zeros(2)
    return State(np.array([pose[0, 3], pose[2, 3]]), fwd, lat, hl, hw, v)


def sat_overlap(a: State, b: State) -> bool:
    d = b.pos - a.pos
    for axis in (a.fwd, a.lat, b.fwd, b.lat):
        ra = abs(float(np.dot(axis, a.fwd))) * a.hl + abs(float(np.dot(axis, a.lat))) * a.hw
        rb = abs(float(np.dot(axis, b.fwd))) * b.hl + abs(float(np.dot(axis, b.lat))) * b.hw
        if abs(float(np.dot(d, axis))) > ra + rb:
            return False
    return True


def support_radius(s: State, direction: np.ndarray) -> float:
    n = float(np.linalg.norm(direction))
    if n < 1e-9:
        return 0.5 * (s.hl + s.hw)
    u = direction / n
    return s.hl * abs(float(np.dot(u, s.fwd))) + s.hw * abs(float(np.dot(u, s.lat)))


def gap_between(a: State, b: State) -> float:
    d = b.pos - a.pos
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return -1.0
    return n - support_radius(a, d) - support_radius(b, d)


def ttc_constant_velocity(a: State, b: State) -> Optional[float]:
    r = b.pos - a.pos
    rel = b.vel - a.vel
    sp = float(np.linalg.norm(rel))
    if sp < 1e-3:
        return None
    contact = support_radius(a, rel) + support_radius(b, rel)
    bb = float(np.dot(r, rel))
    aa = sp * sp
    disc = bb * bb - aa * (float(np.dot(r, r)) - contact * contact)
    if disc < 0:
        return None
    sq = math.sqrt(disc)
    cand = [(-bb - sq) / aa, (-bb + sq) / aa]
    cand = [c for c in cand if c >= 0]
    return min(cand) if cand else None


def _rollout_contact(a: State, b: State, decel: float, t_r: float, horizon: float = HORIZON) -> bool:
    pa, pb = a.pos.copy(), b.pos.copy()
    speed = float(np.linalg.norm(a.vel))
    direction = (a.vel / speed) if speed > 1e-6 else a.fwd
    n = int(round(horizon / DT))
    for k in range(1, n + 1):
        t = k * DT
        if t <= t_r:
            pa = pa + a.vel * DT
        else:
            speed = max(0.0, speed - decel * DT)
            pa = pa + direction * speed * DT
        pb = pb + b.vel * DT
        sa = State(pa, a.fwd, a.lat, a.hl, a.hw, a.vel)
        sb = State(pb, b.fwd, b.lat, b.hl, b.hw, b.vel)
        if sat_overlap(sa, sb):
            return True
    return False


def required_decel(a: State, b: State, t_r: float = T_REACTION) -> float:
    """最小避免接触减速度；0=不撞，inf=能力内（60）也避不开。"""
    if not _rollout_contact(a, b, 0.0, t_r):
        return 0.0
    if _rollout_contact(a, b, A_MAX_NUM, t_r):
        return float("inf")
    lo, hi = 0.0, A_MAX_NUM
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if _rollout_contact(a, b, mid, t_r):
            lo = mid
        else:
            hi = mid
    return float(hi)


def phase_of_v2(p_hit0: float, p_c: float, kappa: float, eps: float = 0.05) -> str:
    """与 `phase_zones` v2 **完全一致**的四档（§3.2），顺序不能换。

    为什么必须同源：`scene_kg` 边的 `level` 与 `phase_zones` 的 `zone` 若各写一套，
    会出现"图上标 danger、判据说 warning"——不报错、不越界，只是两个定义在对齐
    （§15.1 的静默漂移）。所以这里是同一段判断的第二份拷贝：**改一边必须改另一边**，
    由 `tools/verify_metrics.py` 的 A3 与 T31 的一致性检查兜底。
    """
    ph = float(p_hit0)
    if ph <= float(eps) + 1e-12:      # 与 phase_zones 一致：eps=0 时 p_hit0=0 必须是 safe
        return "safe"
    if float(p_c) >= 1.0 - float(eps):
        return "warn"
    if float(kappa) >= 1.0 - float(eps):
        return "danger"
    return "occurrence"


def phase_of(a_req: Optional[float], cap: float = CAP_BRAKE) -> str:
    """旧口径（a_req 四档）。**@deprecated**：仅用于 `level_source="a_req"` 的回归路径。"""
    if a_req is None:
        return "na"
    if not math.isfinite(a_req):
        return "occurrence"
    if a_req <= 1e-6:
        return "safe"
    if a_req <= A_COMFORT:
        return "warn"
    if a_req <= cap:
        return "danger"
    return "occurrence"


# --------------------------------------------------------------------------- 序列 / GT
def pair_series(source: PoseSource, pair: Tuple[Any, Any], frames: Sequence[int],
                t_r: float = T_REACTION, cap: float = CAP_BRAKE) -> List[Dict[str, Any]]:
    a, b = pair
    rows = []
    for f in frames:
        sa, sb = state_of(source, a, f), state_of(source, b, f)
        if sa is None or sb is None:
            continue
        ar_ab = required_decel(sa, sb, t_r)
        ar_ba = required_decel(sb, sa, t_r)
        a_req = min(ar_ab, ar_ba)
        rows.append({"frame": int(f), "a_req": a_req, "a_ab": ar_ab, "a_ba": ar_ba,
                     "ttc": ttc_constant_velocity(sa, sb), "gap": gap_between(sa, sb),
                     "level": phase_of(a_req, cap)})
    return rows


def _pose_of_state(s: State) -> np.ndarray:
    """把 `State` 还原成 4x4 位姿（判据侧要这形态）。

    State.fwd 是 (x, z) 的前向单位向量、lat 是它的左向（即 `fwd` 逆时针 90°），
    与仓库"局部 z = 前进、局部 x = 横向"的约定一一对应。
    """
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 2] = float(s.lat[0]), float(s.fwd[0])
    m[2, 0], m[2, 2] = float(s.lat[1]), float(s.fwd[1])
    m[0, 3], m[2, 3] = float(s.pos[0]), float(s.pos[1])
    return m


def avoid_series(source: PoseSource, pair: Tuple[Any, Any], frames: Sequence[int],
                 params: Optional[Dict[str, Any]] = None,
                 modes: Any = None) -> List[Dict[str, Any]]:
    """逐帧的 p_hit0 / p_c / κ（用 `avoid_solver` 在 State 上算）。

    为什么需要它：`gt_lrp` 的 κ 口径（最后一个"仍存在概率上可躲开"的帧）与旧的
    a_req 口径不是同一时刻（§I15.1），不把两条曲线都算出来就没法报告差异分布。
    只在离线分析里用，单帧成本 ~10 ms，不接进实时路径。
    """
    try:
        import avoid_solver as _A
        import mode_set as _M
        import phase_zones as _P
    except Exception:  # noqa: BLE001
        return []
    a, b = pair
    p = dict(_P.PHASE_PARAMS_DEFAULT)
    p["legacy_mode"] = False
    if params:
        p.update({k: v for k, v in params.items() if v is not None})
    z = np.zeros(3, dtype=np.float64)
    out: List[Dict[str, Any]] = []
    for f in frames:
        sa, sb = state_of(source, a, f), state_of(source, b, f)
        if sa is None or sb is None:
            continue
        da = list(source.dims(a))
        db = list(source.dims(b))
        try:
            ms = modes
            if ms is None:
                ms, _ = _M.build_modes(_P._pair_params(p, db), {})
            r = _A.solve_pair(_pose_of_state(sa), np.array([sa.vel[0], 0.0, sa.vel[1]]), z, da,
                              _pose_of_state(sb), np.array([sb.vel[0], 0.0, sb.vel[1]]), z, db,
                              _P._class_of(db), p, modes=ms)
        except Exception:  # noqa: BLE001
            continue
        out.append({"frame": int(f), "p_hit0": float(r.p_hit0), "p_c": float(r.p_c),
                    "kappa": float(r.kappa), "worst_mode": r.worst_mode})
    return out


def gt_lrp(source: PoseSource, pair: Tuple[Any, Any], frames: Sequence[int],
           t_r: float = T_REACTION, cap: float = CAP_BRAKE,
           lrp_def: str = "a_req", eps: float = 0.05,
           with_kappa: bool = True) -> Dict[str, Any]:
    """碰撞对的 GT_LRP，**同时**输出两种口径（§I15-B）。

    `lrp_def` 只决定返回的 `lrp` 字段取哪一个，`lrp_a_req` 与 `lrp_kappa` 始终都在：
      * "a_req" ：最后一个 min(a_ab, a_ba) ≤ cap 的帧（旧口径，回归用）；
      * "kappa" ：最后一个 κ ≥ 1-ε 的帧；若无解则回落到 p_c ≥ 1-ε。
                  语义是"仍然存在概率上可躲开"的最后时刻，与 v2 的 zone 同源。
    两种口径**不是同一时刻**，这正是要同时报告的理由（论文里"平均差 X 帧"）。
    """
    fc = source.first_contact()
    if not source.has_collision():
        return {"pair": list(pair), "lrp": None, "first_contact": fc, "series": [],
                "responder": None, "first_warning": None, "tau_w": 0.0}
    use = [int(f) for f in frames if fc is None or int(f) < int(fc)]
    series = pair_series(source, pair, use, t_r, cap)
    danger = [r["frame"] for r in series if math.isfinite(r["a_req"]) and r["a_req"] <= cap
              and r["a_req"] > 1e-6]
    warn = [r["frame"] for r in series if math.isfinite(r["a_req"]) and 0 < r["a_req"] <= A_COMFORT]
    lrp = max(danger) if danger else (max(warn) if warn else None)
    # responder：LRP 当帧需求更小的一方（谁还能动）
    responder = None
    if lrp is not None:
        row = next((r for r in series if r["frame"] == lrp), None)
        if row is not None:
            responder = pair[0] if row["a_ab"] <= row["a_ba"] else pair[1]
    lrp_kappa = None
    kappa_rows: List[Dict[str, Any]] = []
    if with_kappa:
        kappa_rows = avoid_series(source, pair, use)
        ok_k = [r["frame"] for r in kappa_rows if r["kappa"] >= 1.0 - eps]
        ok_c = [r["frame"] for r in kappa_rows if r["p_c"] >= 1.0 - eps]
        lrp_kappa = max(ok_k) if ok_k else (max(ok_c) if ok_c else None)
    chosen = lrp_kappa if str(lrp_def).lower() == "kappa" else lrp
    diff = None
    if lrp is not None and lrp_kappa is not None:
        diff = int(lrp_kappa) - int(lrp)
    return {"pair": list(pair), "lrp": chosen, "lrp_def": str(lrp_def),
            "lrp_a_req": lrp, "lrp_kappa": lrp_kappa, "lrp_diff_frames": diff,
            "eps": float(eps), "first_contact": fc,
            "series": series, "kappa_series": kappa_rows, "responder": responder,
            "first_warning": min(warn) if warn else None,
            "tau_w": len(warn) / source.fps if warn else 0.0}


# --------------------------------------------------------------------------- 预报
def forecast_pole(series: Sequence[Tuple[int, float]], t_now: int, window: int = 5,
                  beta: float = 1.0) -> Dict[str, Any]:
    """在 a_req = K/(t*-t)^β 上做局部拟合；返回 t*, t_cap, 残差与点数。

    两个估计器都算：
      * line：a_req^{-1/β} 对 t 线性外推（快，但在凸曲线上偏差大）；
      * pole：对候选 t* 网格搜索，最小二乘解 K（hq 上实测更准，作为主估计）。
    """
    pts = [(f, a) for f, a in series if f <= t_now][-window:]
    pts = [(f, a) for f, a in pts if math.isfinite(a) and a > 1e-3]
    out: Dict[str, Any] = {"t_star": None, "t_cap": None, "resid": None,
                           "n": len(pts), "beta": float(beta), "slope": None,
                           "t_star_line": None, "t_cap_line": None}
    if len(pts) < 3:
        return out
    ts = np.array([p[0] for p in pts], dtype=np.float64)
    ar = np.array([p[1] for p in pts], dtype=np.float64)
    # --- 线性化估计（保留作对照） ---
    y = ar ** (-1.0 / beta)
    A = np.stack([ts, np.ones_like(ts)], axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    slope, intercept = float(coef[0]), float(coef[1])
    out["slope"] = slope
    if slope < -1e-9:
        c = -slope
        t_star_line = intercept / c
        if t_now - 2.0 < t_star_line < t_now + 60.0:
            out["t_star_line"] = float(t_star_line)
            out["t_cap_line"] = float(t_star_line - 1.0 / (c * CAP_BRAKE ** (1.0 / beta)))
    # --- 极点网格搜索（主估计） ---
    best = None
    for cand in np.arange(t_now + 0.2, t_now + 40.0, 0.1):
        u = np.maximum(1e-6, cand - ts) ** (-beta)
        K = float(np.dot(u, ar) / max(1e-12, np.dot(u, u)))
        pred = K * u
        ss = float(np.sum((ar - pred) ** 2) / max(1e-12, np.sum(ar ** 2)))
        if best is None or ss < best[1]:
            best = (float(cand), ss, K)
    if best is not None:
        t_star, ss, K = best
        t_cap = t_star - (K / CAP_BRAKE) ** (1.0 / beta)
        out.update({"t_star": float(t_star), "t_cap": float(t_cap),
                    "resid": float(math.sqrt(max(0.0, ss))), "K": float(K)})
    return out


def build_actor_series(source: PoseSource, pair: Tuple[Any, Any], frames: Sequence[int],
                       param_sets: Sequence[Tuple[float, float]] = PARAM_SETS
                       ) -> Dict[str, Dict[Any, List[Tuple[int, float]]]]:
    """为每个参数集预计算两主体的 a_req 序列（只算一次，供逐帧预报切片）。"""
    a, b = pair
    out: Dict[str, Dict[Any, List[Tuple[int, float]]]] = {}
    for tr, cap in param_sets:
        ser = pair_series(source, pair, frames, tr, cap)
        out[f"{tr:.2f}/{cap:.2f}"] = {
            a: [(r["frame"], r["a_ab"]) for r in ser],
            b: [(r["frame"], r["a_ba"]) for r in ser],
        }
    return out


def forecast_lrp(source: PoseSource, pair: Tuple[Any, Any], t_now: int,
                 frames: Optional[Sequence[int]] = None, beta: float = 1.0,
                 window: int = 5, param_sets: Sequence[Tuple[float, float]] = PARAM_SETS,
                 actor_series: Optional[Dict[str, Dict[Any, List[Tuple[int, float]]]]] = None) -> Dict[str, Any]:
    """在 t_now 处输出 LRP 的 p10/p50/p90（对 t_r 与 cap 做敏感性）。"""
    frames = list(frames if frames is not None else source.frames())
    use = [f for f in frames if int(f) <= int(t_now)]
    if actor_series is None:
        actor_series = build_actor_series(source, pair, use, param_sets)
    caps: Dict[str, Any] = {}
    for tr, cap in param_sets:
        keyp = f"{tr:.2f}/{cap:.2f}"
        ser = actor_series.get(keyp) or {}
        best = []
        for key in (pair[0], pair[1]):
            vals = [(f, a) for f, a in ser.get(key, []) if int(f) <= int(t_now)]
            fc = forecast_pole(vals, t_now, window=window, beta=beta)
            # 合理性门：远端的 t_cap（>30 帧）通常是少点拟合的发散解，不能进分位数
            if fc["t_cap"] is not None and t_now < float(fc["t_cap"]) <= t_now + 30.0:
                best.append(fc["t_cap"])
        caps[keyp] = max(best) if best else None
    vals = [v for v in caps.values() if v is not None]
    if not vals:
        return {"t_lrp_p10": None, "t_lrp_p50": None, "t_lrp_p90": None,
                "confidence": 0.0, "abstain": True, "n": 0, "resid": None,
                "by_params": caps, "quantile_source": "param_sensitivity"}
    nominal = caps.get("0.70/8.00") or float(np.median(vals))
    p10, p90 = min(vals), max(vals)
    # 名义拟合的残差/点数（用于置信度）
    a, b = pair
    nominal_ser = actor_series.get("0.70/8.00") or build_actor_series(
        source, pair, use, ((T_REACTION, CAP_BRAKE),)).get("0.70/8.00", {})
    resid, ns = None, 0
    for key in (a, b):
        vals2 = [(f, v) for f, v in nominal_ser.get(key, []) if int(f) <= int(t_now)]
        fc = forecast_pole(vals2, t_now, window=window, beta=beta)
        ns = max(ns, fc["n"])
        if fc["resid"] is not None:
            resid = fc["resid"] if resid is None else max(resid, fc["resid"])
    conf = min(1.0, (ns / 5.0)) * (1.0 / (1.0 + 8.0 * float(resid or 0.0)))
    fc_frame = source.first_contact() if hasattr(source, "first_contact") else None
    abstain = bool(ns < 3 or nominal is None or nominal <= t_now or nominal > t_now + 30)
    # 关键诚实性门：预测晚于真实接触帧 = 外推发散；此时必须弃权，不能当点估计报
    if fc_frame is not None and nominal is not None and float(nominal) > float(fc_frame) + 1.0:
        abstain = True
    return {"t_lrp_p10": float(p10), "t_lrp_p50": float(nominal), "t_lrp_p90": float(p90),
            "confidence": float(conf), "abstain": abstain, "n": int(ns),
            "resid": None if resid is None else float(resid), "by_params": caps,
            # p10/p90 是 t_r/cap 参数集的 min/max（敏感性区间），不是后验分位数
            "quantile_source": "param_sensitivity"}


def forecast_trace(source: PoseSource, pair: Tuple[Any, Any], frames: Sequence[int],
                   beta: float = 1.0, window: int = 5, param_sets=PARAM_SETS) -> List[Dict[str, Any]]:
    """逐帧预报；a_req 序列只算一次（否则 60 帧样本会做 O(T^2) 次 rollout）。"""
    frames = [int(f) for f in frames]
    actor_series = build_actor_series(source, pair, frames, param_sets)
    out = []
    for f in frames:
        fc = forecast_lrp(source, pair, int(f), frames=frames, beta=beta,
                          window=window, param_sets=param_sets, actor_series=actor_series)
        out.append({"frame": int(f), **fc})
    return out


def lead_time(fc: Dict[str, Any], t_now: int) -> Optional[float]:
    if fc.get("t_lrp_p50") is None:
        return None
    return float(fc["t_lrp_p50"]) - float(t_now)
