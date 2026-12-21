"""统一参数化生成引擎（motion primitives + 声明式场景计划）。

把事故生成拆成两层，替换 `corner_case` 里逐类型硬编码的 `_gen_*`：

1. **运动原语（primitives）**：可复用的轨迹写入逻辑（布局、追击碰撞、横移、刹停、静止）。
2. **场景计划（plans）**：声明式地"组合原语 + 采样参数"来描述一种事故类型。

新增/调事故类型时，只需写一个 `plan_xxx(ctx)`，复用原语，不再新写一套硬编码循环。

- 已迁移：rear-end / head-on / intersection-tbone / lane-change-cutin /
  hard-brake / cut-out-reveal（覆盖主要原语）。
- 尚未迁移（仍走 corner_case._gen_* 的复合场景）：pedestrian-crossing、
  chain-reaction-rear-end / cutin-brake-pileup / occluded-pedestrian-pileup。
"""
from __future__ import annotations

import numpy as np

from corner_case import (
    _apply_initial_pair_layout,
    _apply_brake_decel,
    _brake_track_after,
    _simulate_pursuit_collision,
    _make_intercepting_pedestrian,
    _retarget_pedestrian,
    _simulate_pedestrian,
    _ensure_participant,
    _ensure_chain_roles,
    _ensure_cutin_roles,
    _ensure_occluded_roles,
    _obb_radius_along,
    _sample_float,
    _severity_scale,
    _ground_right,
    _heading,
    _speed_mps,
    _get_dimensions,
    _pose_with_center,
    _pose_facing,
    _write_pose,
    _smoothstep,
)


class _Ctx:
    """执行上下文：解析角色、采样参数，收集 affected/synth/sim/collision_pair。"""

    def __init__(self, tm, scenario, roles, frames, fps, intensity, enable_physics, sampling):
        self.tm = tm
        self.scenario = scenario
        self.frames = frames
        self.fps = fps
        self.intensity = intensity
        self.enable_physics = enable_physics
        self.sampling = sampling
        self.roles = {k: (int(v) if v is not None else None) for k, v in roles.items()}
        self.synth: list = []
        self.affected: list = []
        self.collision_pair = None
        self.sim = None
        self.natural = None   # 自然冲突生成的附加结果（冲突类型/速度因子等）
        self.collision_frames: list = []   # 所有碰撞帧（连环事故可能有多处撞击）
        self.trace: list = []   # 生成计划的可追溯轨迹：[(op, params, why)] —— 论文可解释性的核心

    def record(self, op: str, why: str = "", **params):
        """记录一步生成操作（运动原语 + 参数 + 原因），构成**可追溯的生成链路**。

        这是"参数化生成可解释"的落点：任何一次事故都能回答
        "由哪几步原语组合而成、每步的参数是什么、为什么这么做"。
        """
        entry = {"op": op}
        if params:
            entry["params"] = {k: (round(float(v), 3) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                               for k, v in params.items()}
        if why:
            entry["why"] = why
        self.trace.append(entry)

    def ensure(self, key, anchor_key=None):
        """若角色未指定则自动合成；返回 track_id。"""
        tid = self.roles.get(key)
        if tid is not None:
            return int(tid)
        anchor = self.roles.get(anchor_key)
        if anchor is None:
            raise ValueError(f"{self.scenario} 缺少角色 '{key}'（且无锚点 '{anchor_key}'）")
        tid, made = _ensure_participant(self.tm, None, self.scenario, key, anchor,
                                        self.frames, self.fps, self.intensity)
        if made:
            self.synth.append(int(tid))
        self.roles[key] = int(tid)
        return int(tid)

    def finish(self):
        if isinstance(self.sim, dict) and self.collision_frames:
            self.sim = dict(self.sim)
            self.sim["collision_frames"] = sorted(set(int(c) for c in self.collision_frames))
        return (self.affected, self.synth, self.collision_pair, self.sim, self.natural, self.trace)


# ==================== 运动原语 ====================

def _road_model(ctx):
    """场景高精地图模型；没有地图时返回 None（所有道路原语安全退化成旧逻辑）。"""
    try:
        return ctx.tm._road_model()
    except Exception:  # noqa: BLE001
        return None


def _road_route_for(ctx, track, need_m: float = 120.0, lane=None, f0=None):
    """取某 track 起点所在车道、沿车道图向前的一段中心线。

    返回 {rm, lane, pts, s0, total, dims, pose0}；失败返回 None。
    """
    import road_rules as rr
    rm = _road_model(ctx)
    if rm is None:
        return None
    f0 = int(ctx.frames[0] if f0 is None else f0)
    pose0 = ctx.tm.get_track_pose(int(track), f0)
    if pose0 is None:
        return None
    pose0 = np.asarray(pose0, dtype=np.float64)
    c0 = pose0[:3, 3].copy()
    fwd = pose0[:3, 2].copy()
    if lane is None:
        lane, d = rm.lane_at(c0[[0, 2]], heading=fwd, max_d=8.0)
        if lane is None or float(d) > 6.0:
            return None
    route = rm.route_forward(c0[[0, 2]], lane=lane, heading=fwd,
                             distance=max(float(need_m), 80.0))
    if route is None:
        return None
    P = np.asarray(route['pts'], dtype=np.float64)
    if P is None or len(P) < 2:
        return None
    total = float(rr.polyline_total(P))
    s0 = float(rr.project_arc(P, c0[[0, 2]]))
    if not np.isfinite(s0) or s0 < -0.5 or s0 > total - 1.0:
        return None
    dims = _get_dimensions(ctx.tm, int(track))
    import road_rules as _rr
    _c0, _ = _rr.sample_polyline(P, s0)
    y_off = float(pose0[1, 3]) - float(_c0[1]) if _c0 is not None else 0.0
    return {'rm': rm, 'lane': str(lane), 'pts': P, 's0': s0, 'total': total,
            'dims': dims, 'pose0': pose0, 'f0': f0, 'y_offset': y_off}


def _road_pose_at(ctx, route, s, base_pose, dims, lateral=0.0, backward=False):
    """在车道中心线上按弧长 s 取位姿：位置贴车道、朝向取切线、y 用路面高度校准。"""
    import road_rules as rr
    c, tang = rr.sample_polyline(route['pts'], float(s))
    if c is None:
        return None
    h = np.array([float(tang[0]), 0.0, float(tang[2])], dtype=np.float64)
    if backward:
        h = -h
    hn = float(np.linalg.norm(h))
    if hn < 1e-6:
        return None
    h = h / hn
    if abs(float(lateral)) > 1e-6:
        c = np.asarray(c, dtype=np.float64).copy()
        right = _ground_right(h)
        c[0] += float(lateral) * float(right[0])
        c[2] += float(lateral) * float(right[2])
    # 高度用“地图折线 y + 该车原轨迹的常量 offset”，不用 4DGS ground_y_at：
    # 重建覆盖外它会把横穿车估到 y=-0.7。offset 由每条 route 在起点处标定。
    c[1] = float(c[1]) + float(route.get('y_offset', 0.0))
    return _pose_facing(base_pose, c, h)


def _road_batch_write(ctx, track, writes):
    for f, wp in writes:
        _write_pose(ctx.tm, int(track), int(f), wp)


def prim_road_regularize(ctx, track, speed=None, lateral=0.0):
    """沿高精地图车道中心线铺整段基轨迹（替代“从首帧朝向拉直线”）。

    这是解决“生成的车不按道路走、直接穿过路口/草地”的核心：只有在地图可用、
    车辆起点在车道附近时才启用；否则返回 False，由旧 `prim_regularize` 兜底。
    """
    f0 = int(ctx.frames[0])
    pose0 = ctx.tm.get_track_pose(int(track), f0)
    if pose0 is None:
        return False
    dims = _get_dimensions(ctx.tm, int(track))
    if speed is None:
        speed = max(_speed_mps(ctx.tm, int(track), f0, ctx.fps), 0.0)
    try:
        speed = min(float(speed), float(_road_model(ctx).speed_limit_mps(
            _road_route_for(ctx, track, need_m=90.0)['lane'])) * 0.98)
    except Exception:  # noqa: BLE001
        pass
    need = max(70.0, float(speed) * (len(ctx.frames) / max(1e-6, ctx.fps)) * 1.6 + 30.0)
    route = _road_route_for(ctx, track, need_m=need)
    if route is None:
        return False
    dt = 1.0 / max(1e-6, float(ctx.fps))
    base = np.asarray(pose0, dtype=np.float64).copy()
    writes = []
    for i, f in enumerate(ctx.frames):
        s = route['s0'] + float(speed) * dt * i
        if s > route['total'] - 0.5:
            break
        wp = _road_pose_at(ctx, route, s, base, dims, lateral=lateral)
        if wp is not None:
            writes.append((int(f), wp))
    if len(writes) < max(2, int(0.85 * len(ctx.frames))):
        return False
    _road_batch_write(ctx, track, writes)
    ctx.record("road_regularize", why="沿高精地图车道中心线铺基轨迹（保留转弯/贴地/限速）",
               track=int(track), lane=route['lane'], speed_mps=round(float(speed), 2),
               start_arc_m=round(float(route['s0']), 1))
    return True


def prim_regularize(ctx, track, speed=None, heading=None):
    """把 track 在整段生成窗口内重写成干净基轨迹。

    有高精地图且车辆在车道附近时，沿**车道中心线**铺（保留转弯/贴地/限速）；
    否则退回旧的“从起始帧出发的匀速直线”。
    """
    if heading is None and prim_road_regularize(ctx, track, speed=speed):
        return True
    f0 = ctx.frames[0]
    pose0 = ctx.tm.get_track_pose(track, f0)
    if pose0 is None:
        return False
    pose0 = np.asarray(pose0, dtype=np.float32).copy()
    c0 = pose0[:3, 3].copy()
    if heading is None:
        heading = _heading(ctx.tm, track, f0)
    heading = np.asarray(heading, dtype=np.float32).copy()
    heading[1] = 0.0
    hn = float(np.linalg.norm(heading))
    heading = np.array([1.0, 0.0, 0.0], dtype=np.float32) if hn < 1e-6 else heading / hn
    if speed is None:
        speed = max(_speed_mps(ctx.tm, track, f0, ctx.fps), 0.0)
    dt = 1.0 / ctx.fps
    # 先把目标位姿全部算好再写：逐帧读-改-写会让 `_apply_auto_heading` 读到
    # "半改轨迹"并推出反向朝向（车头 180° 翻转、yaw_rate 爆表）。
    pose0_rot = pose0[:3, :3].copy()
    writes = []
    for i, f in enumerate(ctx.frames):
        c = c0 + heading * (float(speed) * dt * i)
        c[1] = c0[1]
        wp = _pose_with_center(pose0, c)
        if speed < 0.5:
            wp[:3, :3] = pose0_rot      # 静止：朝向锁定，避免原始噪声让车头乱转
        writes.append((f, wp))
    for f, wp in writes:
        _write_pose(ctx.tm, track, f, wp)
    return True


def _road_layout_pair(ctx, rear, front, gap, lateral, rear_speed, front_speed,
                      front_heading_sign=1.0):
    """同一车道/相邻车道上的两车布局：两车都沿车道中心线，不再各自拉直线。"""
    f0 = int(ctx.frames[0])
    rear = int(rear)
    front = int(front)
    rear_route = _road_route_for(ctx, rear, need_m=max(90.0, abs(float(gap)) + 50.0))
    if rear_route is None:
        return False
    try:
        lim = float(rear_route['rm'].speed_limit_mps(rear_route['lane']))
        rear_speed = min(float(rear_speed), max(3.0, lim * 1.15))
        front_speed = min(float(front_speed), max(3.0, lim * 1.15))
    except Exception:  # noqa: BLE001
        pass
    need = abs(float(gap)) + max(float(rear_speed), float(front_speed)) * (
        len(ctx.frames) / max(1e-6, ctx.fps)) + 50.0
    route = _road_route_for(ctx, rear, need_m=need)
    if route is None:
        return False
    s_r = float(route['s0'])
    s_f = s_r + float(gap)
    if s_f < 1.0 or s_f > route['total'] - 5.0:
        return False
    dims_r = _get_dimensions(ctx.tm, rear)
    dims_f = _get_dimensions(ctx.tm, front)
    base_r = np.asarray(ctx.tm.get_track_pose(rear, f0), dtype=np.float64)
    base_f = np.asarray(ctx.tm.get_track_pose(front, f0), dtype=np.float64)
    dt = 1.0 / max(1e-6, float(ctx.fps))
    writes_r, writes_f = [], []
    for i, f in enumerate(ctx.frames):
        sr = s_r + float(rear_speed) * dt * i
        sf = s_f + float(front_heading_sign) * float(front_speed) * dt * i
        if not (0.5 < sr < route['total'] - 0.5) or not (0.5 < sf < route['total'] - 0.5):
            break
        wr = _road_pose_at(ctx, route, sr, base_r, dims_r, lateral=0.0, backward=False)
        wf = _road_pose_at(ctx, route, sf, base_f, dims_f, lateral=float(lateral),
                           backward=float(front_heading_sign) < 0.0)
        if wr is None or wf is None:
            break
        writes_r.append((int(f), wr))
        writes_f.append((int(f), wf))
    if len(writes_r) < max(2, int(0.85 * len(ctx.frames))):
        return False
    _road_batch_write(ctx, rear, writes_r)
    _road_batch_write(ctx, front, writes_f)
    ctx.record("road_layout_pair", why="两车沿同一高精地图车道路由布局（前车在前方 gap，横向 offset 沿车道法向）",
               rear=int(rear), front=int(front), lane=route['lane'],
               gap_m=round(float(gap), 2), lateral_m=round(float(lateral), 2),
               rear_speed_mps=round(float(rear_speed), 2),
               front_speed_mps=round(float(front_speed), 2),
               front_heading_sign=float(front_heading_sign))
    ctx.road_layout = True
    return True


def prim_layout_pair(ctx, rear, front, gap, lateral, rear_speed, front_speed, front_heading_sign=1.0):
    """把两车沿 rear 航向摆成 gap/lateral/速度（同时写满整段窗口，天然覆盖 100%）。"""
    ctx.road_layout = False
    if _road_layout_pair(ctx, rear, front, gap, lateral, rear_speed, front_speed,
                         front_heading_sign=front_heading_sign):
        return
    _apply_initial_pair_layout(ctx.tm, rear, front, ctx.frames, ctx.fps, gap,
                               lateral_offset_m=lateral,
                               rear_speed_mps=rear_speed,
                               front_speed_mps=front_speed,
                               front_heading_sign=front_heading_sign)


def prim_pursue(ctx, attacker, victim, severity_scale=1.0, victim_brake_decel=0.0,
                victim_brake_frame=None, attacker_lateral=0.0, victim_lateral=0.0,
                lateral_ramp=(0.0, 1.0), max_accel=None, impact_frame=None,
                victim_follow_track=False):
    """限加速度追击碰撞（含可选前车制动 + 可选横向偏移）。返回 sim dict。"""
    sim = _simulate_pursuit_collision(
        ctx.tm, attacker, victim, ctx.frames, ctx.fps, ctx.intensity * severity_scale,
        enable_physics=ctx.enable_physics,
        victim_brake_decel=victim_brake_decel,
        victim_brake_frame=victim_brake_frame,
        attacker_lateral=attacker_lateral,
        victim_lateral=victim_lateral,
        lateral_ramp=lateral_ramp,
        max_accel=max_accel,
        impact_frame=impact_frame,
        victim_follow_track=bool(victim_follow_track),
    )
    if sim and sim.get("collision_frame") is not None:
        ctx.collision_frames.append(int(sim["collision_frame"]))
    return sim


def prim_lateral_sweep(ctx, track, lat_from, lat_to, delay_s=0.0, duration=1.0,
                       direction=None):
    """沿 direction（默认物体右向量）把横向量从 lat_from 平滑渐变到 lat_to。"""
    n = len(ctx.frames)
    dt_total = max(0.1, n / ctx.fps)
    if direction is None:
        direction = _ground_right(_heading(ctx.tm, track, ctx.frames[0]))
    direction = np.asarray(direction, dtype=np.float32)
    direction[1] = 0.0
    # 批量读 → 批量写（逐帧读-改-写会触发自动朝向误判，见 prim_regularize 注释）
    bases = [ctx.tm.get_track_pose(track, f) for f in ctx.frames]
    writes = []
    for i, f in enumerate(ctx.frames):
        base_pose = bases[i]
        if base_pose is None:
            continue
        base_c = np.asarray(base_pose, dtype=np.float32)[:3, 3].copy()
        t = i / max(1, n - 1)
        u = (t - delay_s / dt_total) / max(1e-6, duration)
        sm = _smoothstep(max(0.0, min(1.0, u)))
        off = float(lat_from) + (float(lat_to) - float(lat_from)) * sm
        new_c = base_c + direction * off
        new_c[1] = base_c[1]
        writes.append((f, _pose_with_center(base_pose, new_c)))
    for f, wp in writes:
        _write_pose(ctx.tm, track, f, wp)


def prim_lateral_shift(ctx, track, lateral, delay_s=0.0, duration=1.0):
    """把 track 沿其右侧做 smoothstep 横移（变道/闪开）。

    横向"右"向量**在起始帧固定一次**（不用逐帧航向），否则噪声轨迹会让横移方向乱跳、
    产生巨额加速度。要求调用方先把轨迹 `prim_regularize` 成干净基轨迹。
    """
    prim_lateral_sweep(ctx, track, 0.0, lateral, delay_s=delay_s, duration=duration)


def _road_brake_after(ctx, track, begin_frame, mode="stop", decel=6.0, severity=1.0):
    """沿车道中心线做制动/减速；制动过程中仍贴车道转弯，而不是直线冲出去。"""
    import road_rules as rr
    begin_frame = int(begin_frame)
    f0 = int(ctx.frames[0])
    pose_b = ctx.tm.get_track_pose(int(track), begin_frame)
    if pose_b is None:
        return False
    dims = _get_dimensions(ctx.tm, int(track))
    speed0 = max(_speed_mps(ctx.tm, int(track), begin_frame, ctx.fps), 0.0)
    decel = min(max(2.0, float(decel)), 8.0)   # 质量门 max_accel=12，留出采样/差分噪声余量
    need = max(50.0, speed0 * (len(ctx.frames) / max(1e-6, ctx.fps)) * 1.3 + 30.0)
    route = _road_route_for(ctx, track, need_m=need, f0=begin_frame)
    if route is None:
        return False
    base = np.asarray(pose_b, dtype=np.float64).copy()
    dt = 1.0 / max(1e-6, float(ctx.fps))
    post = [f for f in ctx.frames if int(f) >= begin_frame]
    if len(post) < 2:
        return False
    n = max(1, len(post) - 1)
    dist = 0.0
    writes = []
    for i, f in enumerate(post):
        if i > 0:
            if mode == "stop":
                v = max(0.0, speed0 - float(decel) * dt)
                speed0 = v
            else:
                t = i / n
                v = max(0.0, speed0 * severity * max(0.0, 1.0 - 2.2 * t))
            dist += v * dt
        s = route['s0'] + dist
        if s > route['total'] - 0.5:
            break
        wp = _road_pose_at(ctx, route, s, base, dims, lateral=0.0, backward=False)
        if wp is not None:
            writes.append((int(f), wp))
    if len(writes) < max(2, int(0.8 * len(post))):
        return False
    _road_batch_write(ctx, track, writes)
    ctx.record("road_brake", why="制动段沿车道中心线推进，保留转弯/贴地",
               track=int(track), begin_frame=begin_frame,
               mode=str(mode), decel_mps2=round(float(decel), 2))
    return True


def prim_brake_track_after(ctx, track, begin_frame, severity=1.0):
    """多车事故里的二次制动：优先沿车道，失败再退回旧直线实现。"""
    # 恒定减速度比“按窗口比例削速”更平滑；后者在 10fps 下首帧会掉 20%+ 速度，
    # 实测 max_accel 13 m/s²、jerk 19，motion_physical 直接不过。
    if _road_brake_after(ctx, track, begin_frame, mode="stop",
                         decel=max(4.0, 6.0 * float(severity))):
        return True
    from corner_case import _brake_track_after
    _brake_track_after(ctx.tm, int(track), ctx.frames, ctx.fps, int(begin_frame),
                       severity=float(severity))
    return False


def prim_brake_to_stop(ctx, track, decel, begin_frame):
    """从 begin_frame 起以 decel 减速（有地图时沿车道中心线制动）。"""
    if _road_brake_after(ctx, track, begin_frame, mode="stop", decel=decel):
        return
    _apply_brake_decel(ctx.tm, track, ctx.frames, ctx.fps, begin_frame, decel)


def prim_hold_still(ctx, track):
    """把 track 冻结在首帧位置（静止障碍）。"""
    f0 = ctx.frames[0]
    pose0 = ctx.tm.get_track_pose(track, f0)
    if pose0 is None:
        return
    c0 = np.array(pose0, dtype=np.float32)[:3, 3].copy()
    rot0 = np.asarray(pose0, dtype=np.float32)[:3, :3].copy()
    # 批量读 → 批量写，并把朝向锁定到首帧（静止物体不该有 yaw_rate）
    bases = [ctx.tm.get_track_pose(track, f) for f in ctx.frames]
    writes = []
    for f, p in zip(ctx.frames, bases):
        if p is None:
            continue
        wp = _pose_with_center(p, c0)
        wp[:3, :3] = rot0
        writes.append((f, wp))
    for f, wp in writes:
        _write_pose(ctx.tm, track, f, wp)


# ==================== 场景计划 ====================

def plan_rear_end(ctx: _Ctx):
    s = ctx.sampling
    severity = _severity_scale(s, ctx.intensity)
    if ctx.roles.get("attacker") is None and ctx.roles.get("victim") is None:
        raise ValueError("追尾事故至少需要指定肇事车或受害车")
    if ctx.roles.get("attacker") is None:
        ctx.roles["attacker"] = ctx.ensure("attacker", "victim")
    if ctx.roles.get("victim") is None:
        ctx.roles["victim"] = ctx.ensure("victim", "attacker")
    attacker, victim = int(ctx.roles["attacker"]), int(ctx.roles["victim"])

    gap = _sample_float(s, "initial_gap_m", 12.0)
    rel_speed = _sample_float(s, "relative_speed_mps", 6.0) * severity
    lateral = _sample_float(s, "lateral_offset_m", 0.0)
    decel = _sample_float(s, "brake_decel_mps2", 6.0)
    reaction_delay = _sample_float(s, "reaction_delay_s", 0.4)
    victim_speed = max(_speed_mps(ctx.tm, victim, ctx.frames[0], ctx.fps), 2.0)
    attacker_speed = max(victim_speed + rel_speed, 3.0)
    if s.get("collision_severity") == "near_miss":
        lateral = lateral if abs(lateral) >= 0.8 else (0.9 if lateral >= 0 else -0.9)
    # 保证在窗口内追得上，同时**不要**把采样 gap 压成固定 0.6 s：
    # 旧实现 `rel*0.6+2` 与窗口长度无关，24 帧时把 12–16 m 的设计间距压到 5–8 m，
    # 导致样本 f0 就贴近、没有预警段（cc_dataset_hq 的根因）。
    # 新口径：按窗口时长的 55% 作为碰撞目标，留出 ~45% 的 warning/danger 前史；
    # 上限仍保证窗口内追得上（85% 窗口）。
    _T = len(ctx.frames) / max(1e-6, ctx.fps)
    gap_cap = max(5.0, rel_speed * (0.55 * _T) + 2.0)
    gap = max(4.0, min(gap, gap_cap))
    gap = min(gap, max(4.0, rel_speed * _T * 0.85))

    ctx.record("layout_pair", why="沿同向航向把肇事车与受害车摆成 gap/lateral 的干净基轨迹（覆盖整段窗口）",
               gap_m=gap, lateral_m=lateral,
               attacker_speed_mps=attacker_speed, victim_speed_mps=victim_speed)
    prim_layout_pair(ctx, attacker, victim, gap, lateral, attacker_speed, victim_speed)
    brake_frame = ctx.frames[min(len(ctx.frames) - 1, max(0, int(round(reaction_delay * ctx.fps))))]
    pursuit_accel = _sample_float(s, "pursuit_accel_mps2", 4.0 + 3.0 * ctx.intensity)
    impact_s = _sample_float(s, "impact_time_s", 0.0)
    impact_frame = None
    if impact_s > 1e-3:
        impact_frame = int(ctx.frames[0] + round(impact_s * ctx.fps))
        impact_frame = min(impact_frame, ctx.frames[-1])
    else:
        # 不指定时也把碰撞时刻放在窗口 65% 处；否则 _simulate 的默认目标速度
        # 在部分车距/限加速度组合下追不上，输出一个“无事件”的废案例。
        impact_frame = int(ctx.frames[int(max(1, round(0.65 * len(ctx.frames))))])
    ctx.record("pursue_collision", why="肇事车限加速度追击；受害车在 brake_frame 起以 decel 制动，制造反应时间窗口",
               severity=severity, victim_brake_decel_mps2=decel, brake_frame=int(brake_frame),
               pursuit_accel_mps2=round(float(pursuit_accel), 3),
               impact_frame=impact_frame)
    ctx.sim = prim_pursue(ctx, attacker, victim, severity, decel, brake_frame,
                          max_accel=pursuit_accel, impact_frame=impact_frame,
                          victim_follow_track=bool(getattr(ctx, "road_layout", False)))
    # 兜底：仍没撞上就把初始车距压到 4m、相对速度提高 2m/s 再跑一次。
    if not (isinstance(ctx.sim, dict) and ctx.sim.get("collided")):
        ctx.record("retry_close", why="首次追击未在窗口内接触，压缩到 4m 车距并提高接近速度重试")
        prim_layout_pair(ctx, attacker, victim, 4.0, lateral,
                         max(attacker_speed, victim_speed + rel_speed + 2.0), victim_speed)
        ctx.sim = prim_pursue(ctx, attacker, victim, max(1.0, severity), decel, brake_frame,
                              max_accel=max(5.0, pursuit_accel),
                              impact_frame=int(ctx.frames[int(0.7 * len(ctx.frames))]),
                              victim_follow_track=bool(getattr(ctx, "road_layout", False)))
    ctx.collision_pair = (attacker, victim)
    ctx.affected = [attacker, victim]


def _find_oncoming_lane(rm, victim_pose):
    """找 victim 旁边、方向相反的一条真实对向车道。"""
    import road_rules as rr
    P0 = np.asarray(victim_pose, dtype=np.float64)
    c0 = P0[:3, 3]
    fwd = P0[:3, 2].copy(); fwd[1] = 0
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-6:
        return None
    fwd /= fn
    best = None
    for lid in rm.lane_ids():
        Q = rm.lane_pts(lid)
        if Q is None or len(Q) < 2:
            continue
        Q2 = np.asarray(Q, dtype=np.float64)[:, [0, 2]]
        dd = np.linalg.norm(Q2 - c0[[0, 2]], axis=1)
        k = int(np.argmin(dd))
        if float(dd[k]) > 12.0:
            continue
        h = rm.lane_dir(lid, Q[k][[0, 2]])
        if h is None:
            continue
        dot = float(np.dot(np.asarray(h, float), fwd[[0, 2]]))
        if dot > -0.55:
            continue
        # 车道足够长，能从前方驶来
        if float(rm.lane_length(lid)) < 18.0:
            continue
        score = float(dd[k])
        if best is None or score < best[0]:
            best = (score, str(lid), Q, k)
    if best is None:
        return None
    return {'lane': best[1], 'pts': np.asarray(best[2], dtype=np.float64), 'nearest_idx': best[3]}


def prim_road_convoy(ctx, lead, middle, rear=None, gap1=8.0, gap2=8.0,
                     lead_speed=None, middle_speed=None, rear_speed=None):
    """把 2–3 辆车沿同一车道前后排成车队，保证它们真的在同一条路上。"""
    lead = int(lead)
    middle = int(middle)
    route = _road_route_for(ctx, lead, need_m=max(100.0, float(gap1) + float(gap2) + 80.0))
    if route is None:
        return False
    s_lead = float(route['s0'])
    s_mid = s_lead - float(gap1)
    s_rear = s_mid - float(gap2) if rear is not None else None
    if s_mid < 3.0 or (s_rear is not None and s_rear < 3.0):
        shift = max(0.0, 4.0 - s_mid) + max(0.0, 4.0 - (s_rear or 0.0))
        s_lead += shift; s_mid += shift
        if s_rear is not None:
            s_rear += shift
    base_lead = np.asarray(ctx.tm.get_track_pose(lead, ctx.frames[0]), dtype=np.float64)
    base_mid = np.asarray(ctx.tm.get_track_pose(middle, ctx.frames[0]), dtype=np.float64)
    dims_l = _get_dimensions(ctx.tm, lead)
    dims_m = _get_dimensions(ctx.tm, middle)
    if lead_speed is None:
        lead_speed = max(_speed_mps(ctx.tm, lead, ctx.frames[0], ctx.fps), 2.0)
    if middle_speed is None:
        middle_speed = max(_speed_mps(ctx.tm, middle, ctx.frames[0], ctx.fps), 2.0)
    n = len(ctx.frames)
    wl, wm, wr = [], [], []
    if rear is not None:
        rear = int(rear)
        base_rear = np.asarray(ctx.tm.get_track_pose(rear, ctx.frames[0]), dtype=np.float64)
        dims_r = _get_dimensions(ctx.tm, rear)
        if rear_speed is None:
            rear_speed = max(_speed_mps(ctx.tm, rear, ctx.frames[0], ctx.fps), 2.0)
    dt = 1.0 / max(1e-6, float(ctx.fps))
    for i, f in enumerate(ctx.frames):
        sl = s_lead + float(lead_speed) * dt * i
        sm = s_mid + float(middle_speed) * dt * i
        if not (1.0 < sl < route['total'] - 1.0) or not (1.0 < sm < route['total'] - 1.0):
            break
        pl = _road_pose_at(ctx, route, sl, base_lead, dims_l)
        pm = _road_pose_at(ctx, route, sm, base_mid, dims_m)
        if pl is None or pm is None:
            break
        wl.append((int(f), pl)); wm.append((int(f), pm))
        if rear is not None:
            sr = s_rear + float(rear_speed) * dt * i
            if not (1.0 < sr < route['total'] - 1.0):
                break
            pr = _road_pose_at(ctx, route, sr, base_rear, dims_r)
            if pr is None:
                break
            wr.append((int(f), pr))
    if len(wl) < max(2, int(0.85 * n)):
        return False
    _road_batch_write(ctx, lead, wl)
    _road_batch_write(ctx, middle, wm)
    if rear is not None and len(wr) >= max(2, int(0.85 * n)):
        _road_batch_write(ctx, rear, wr)
    ctx.road_layout = True
    ctx.record("road_convoy", why="车队沿同一车道中心线排布，前后 gap 来自采样参数",
               lead=int(lead), middle=int(middle), rear=(int(rear) if rear is not None else None),
               lane=route['lane'], gap1_m=round(float(gap1), 2), gap2_m=round(float(gap2), 2))
    return True


def _route_write_sequence(ctx, track, route, s0, speed, lateral=0.0, backward=False):
    """沿 route 从弧长 s0 按速度写完整段窗口；返回覆盖帧数。"""
    f0 = int(ctx.frames[0])
    base = np.asarray(ctx.tm.get_track_pose(int(track), f0), dtype=np.float64)
    dims = _get_dimensions(ctx.tm, int(track))
    route = dict(route)
    import road_rules as _rr
    _c0, _ = _rr.sample_polyline(route['pts'], float(s0))
    route['y_offset'] = float(base[1, 3]) - float(_c0[1]) if _c0 is not None else 0.0
    dt = 1.0 / max(1e-6, float(ctx.fps))
    writes = []
    for i, f in enumerate(ctx.frames):
        s = float(s0) + (-1.0 if backward else 1.0) * float(speed) * dt * i
        if s < 0.5 or s > route['total'] - 0.5:
            break
        wp = _road_pose_at(ctx, route, s, base, dims, lateral=lateral, backward=backward)
        if wp is not None:
            writes.append((int(f), wp))
    if writes:
        _road_batch_write(ctx, track, writes)
    return len(writes)


def _find_crossing_junction(rm, victim_pose):
    """按**几何相交**找一条真正横穿 victim 车道的支路（不依赖 lane_fork 锚点）。

    旧实现用 junction 锚点，锚点可能在相邻车道上（实测差 5~8m），两车“同时到路口”
    仍然擦肩而过。这里直接算两条中心线的最近点：距离 < 3.5m 且交角 55–125° 才算交叉。
    """
    import road_rules as rr
    import math as _m
    P0 = np.asarray(victim_pose, dtype=np.float64)
    c0 = P0[:3, 3].copy()
    fwd = P0[:3, 2].copy(); fwd[1] = 0.0
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-6:
        return None
    fwd /= fn
    v_lane, _d = rm.lane_at(c0[[0, 2]], heading=fwd, max_d=8.0)
    if v_lane is None:
        return None
    vroute = rm.route_forward(c0[[0, 2]], lane=v_lane, heading=fwd, distance=160.0)
    if vroute is None:
        return None
    VP = np.asarray(vroute['pts'], dtype=np.float64)
    vroute['total'] = float(rr.polyline_total(VP))
    V2 = VP[:, [0, 2]]
    s0_v = float(rr.project_arc(VP, c0[[0, 2]]))
    best = None
    for lid in rm.lane_ids():
        if str(lid) == str(v_lane):
            continue
        Q = rm.lane_pts(lid)
        if Q is None or len(Q) < 4:
            continue
        Q2 = np.asarray(Q, dtype=np.float64)[:, [0, 2]]
        if float(rm.lane_length(lid)) < 16.0:
            continue
        # 最近点对（只取 Q 的采样，避免全 pair 内存爆炸）
        step = max(1, len(Q2) // 80)
        qs = Q2[::step]
        d2 = ((qs[:, None, :] - V2[None, :, :]) ** 2).sum(axis=2)
        iq, iv = np.unravel_index(int(np.argmin(d2)), d2.shape)
        dmin = float(np.sqrt(d2[iq, iv]))
        if dmin > 3.5:
            continue
        qi = min(len(Q2) - 1, iq * step)
        vi = int(iv)
        # 交角
        a = max(0, qi - 1); b = min(len(Q2) - 1, qi + 1)
        cd = Q2[b] - Q2[a]
        nc = float(np.linalg.norm(cd))
        if nc < 1e-6:
            continue
        aa = max(0, vi - 1); bb = min(len(V2) - 1, vi + 1)
        vd = V2[bb] - V2[aa]
        nv = float(np.linalg.norm(vd))
        if nv < 1e-6:
            continue
        cd /= nc; vd /= nv
        ang = _m.degrees(_m.acos(max(-1.0, min(1.0, abs(float(cd @ vd))))))
        if ang < 55.0 or ang > 125.0:
            continue
        # victim 交叉点必须在它前方 8~80m
        s_vj = float(rr.project_arc(VP, V2[vi]))
        if s_vj < s0_v + 8.0 or s_vj > s0_v + 90.0:
            continue
        # 横穿车道路由：从该车道起点向前
        cstart = np.asarray(Q[0], dtype=np.float64)
        hstart = np.asarray(Q[1], dtype=np.float64) - cstart; hstart[1] = 0.0
        hn = float(np.linalg.norm(hstart))
        if hn < 1e-6:
            continue
        hstart /= hn
        croute = rm.route_forward(cstart[[0, 2]], lane=lid, heading=hstart,
                                  distance=float(rm.lane_length(lid)) + 90.0)
        if croute is None:
            continue
        CP = np.asarray(croute['pts'], dtype=np.float64)
        croute['total'] = float(rr.polyline_total(CP))
        s_aj = float(rr.project_arc(CP, Q2[qi]))
        if s_aj < 8.0 or s_aj > croute['total'] - 6.0:
            continue
        score = dmin + 0.10 * abs(ang - 90.0) + 0.004 * abs(s_vj - (s0_v + 30.0))
        cand = {'at': np.array([(V2[vi][0] + Q2[qi][0]) * 0.5,
                                float(VP[vi][1]),
                                (V2[vi][1] + Q2[qi][1]) * 0.5], dtype=np.float64),
                'victim_lane': str(v_lane), 'victim_route': vroute,
                's_vj': s_vj, 'cross_lane': str(lid), 'cross_route': croute,
                's_aj': s_aj, 'angle_deg': ang, 'score': score}
        if best is None or score < best['score']:
            best = cand
    return best


def _road_crossing_layout(ctx, attacker, victim, t_hit=1.6):
    """把 attacker 放到一条真正横穿 victim 车道的支路上，双方同时到路口。"""
    import road_rules as rr
    rm = _road_model(ctx)
    if rm is None:
        return False
    f0 = int(ctx.frames[0])
    pv = ctx.tm.get_track_pose(int(victim), f0)
    if pv is None:
        return False
    cross = _find_crossing_junction(rm, np.asarray(pv, dtype=np.float64))
    if cross is None:
        return False
    try:
        v_lim = float(rm.speed_limit_mps(cross['victim_lane']))
        a_lim = float(rm.speed_limit_mps(cross['cross_lane']))
    except Exception:  # noqa: BLE001
        v_lim = a_lim = 12.0
    v_speed = max(3.0, min(v_lim * 0.60, 16.0))
    a_speed = max(3.0, min(a_lim * 0.60, 16.0))
    t_hit = float(t_hit)
    t_hit = min(t_hit, max(0.8, (cross['s_vj'] - 6.0) / max(v_speed, 1e-6)),
                max(0.8, (cross['s_aj'] - 6.0) / max(a_speed, 1e-6)))
    s_v = cross['s_vj'] - v_speed * t_hit
    s_a = cross['s_aj'] - a_speed * t_hit
    if s_v < 3.0 or s_a < 3.0:
        return False
    nv = _route_write_sequence(ctx, victim, cross['victim_route'], s_v, v_speed)
    na = _route_write_sequence(ctx, attacker, cross['cross_route'], s_a, a_speed)
    if nv < max(2, int(0.85 * len(ctx.frames))) or na < 2:
        return False
    ctx.road_layout = True
    ctx.record("junction_crossing", why="victim 沿主路、attacker 沿真正横穿的支路，按同一到达时刻在路口布局",
               victim=int(victim), attacker=int(attacker),
               victim_lane=cross['victim_lane'], cross_lane=cross['cross_lane'],
               angle_deg=round(float(cross['angle_deg']), 1),
               t_hit_s=round(float(t_hit), 2),
               victim_speed_mps=round(float(v_speed), 2),
               attacker_speed_mps=round(float(a_speed), 2),
               junction=[round(float(x), 1) for x in cross['at'][:3]])
    return True


def plan_head_on(ctx: _Ctx):
    # 有地图时优先走“对向车道”布局：两车各自在本车道，避免旧版把前车逆转在同一条车道上。
    if _road_model(ctx) is not None:
        return plan_opposite_headon(ctx)
    s = ctx.sampling
    severity = _severity_scale(s, ctx.intensity)
    if ctx.roles.get("attacker") is None:
        raise ValueError("对向碰撞需要至少指定肇事车")
    ctx.roles["attacker"] = int(ctx.roles["attacker"])
    ctx.roles["victim"] = ctx.ensure("victim", "attacker")
    attacker, victim = int(ctx.roles["attacker"]), int(ctx.roles["victim"])

    gap = _sample_float(s, "initial_gap_m", 30.0)
    rel_speed = _sample_float(s, "relative_speed_mps", 12.0) * severity
    lateral = _sample_float(s, "lateral_offset_m", 0.0)
    if s.get("collision_severity") == "near_miss":
        lateral = lateral if abs(lateral) >= 0.8 else (0.9 if lateral >= 0 else -0.9)
    speed_each = max(rel_speed / 2.0, 3.0)

    ctx.record("layout_pair", why="沿相向航向（front_heading_sign=-1）把两车摆成 gap/lateral 的干净基轨迹",
               gap_m=gap, lateral_m=lateral, speed_each_mps=speed_each)
    prim_layout_pair(ctx, attacker, victim, gap, lateral, speed_each, speed_each, front_heading_sign=-1.0)
    ctx.record("pursue_collision", why="相向追击：限加速度迎面逼近直至 OBB 接触（动量守恒 + 限幅碰撞响应）",
               severity=severity)
    ctx.sim = prim_pursue(ctx, attacker, victim, severity,
                          victim_follow_track=bool(getattr(ctx, "road_layout", False)))
    ctx.collision_pair = (attacker, victim)
    ctx.affected = [attacker, victim]


def plan_opposite_headon(ctx: _Ctx):
    """对向越线/逆行碰撞：victim 正常沿车道前进，attacker 在对向车道迎面驶来。"""
    import road_rules as rr
    s = ctx.sampling
    if ctx.roles.get("attacker") is None and ctx.roles.get("victim") is None:
        raise ValueError("对向越线碰撞至少需要指定一辆车")
    if ctx.roles.get("attacker") is None:
        ctx.roles["attacker"] = ctx.ensure("attacker", "victim")
    if ctx.roles.get("victim") is None:
        ctx.roles["victim"] = ctx.ensure("victim", "attacker")
    attacker, victim = int(ctx.roles["attacker"]), int(ctx.roles["victim"])
    if attacker == victim:
        raise ValueError("对向越线碰撞需要两辆不同的车")
    gap = max(16.0, _sample_float(s, "initial_gap_m", 30.0))
    sev = _severity_scale(s, ctx.intensity)

    def _fallback_same_lane():
        prim_layout_pair(ctx, attacker, victim, min(30.0, gap), 0.0,
                         8.0 * sev, 8.0 * sev, front_heading_sign=-1.0)
        ctx.sim = prim_pursue(ctx, attacker, victim, sev,
                              victim_follow_track=bool(getattr(ctx, "road_layout", False)))
        ctx.collision_pair = (attacker, victim)
        ctx.affected = [attacker, victim]

    route = _road_route_for(ctx, victim, need_m=max(140.0, gap + 100.0))
    if route is None:
        prim_layout_pair(ctx, attacker, victim, gap, 0.0, 8.0 * sev, 8.0 * sev,
                         front_heading_sign=-1.0)
        ctx.sim = prim_pursue(ctx, attacker, victim, sev,
                              victim_follow_track=bool(getattr(ctx, "road_layout", False)))
        ctx.collision_pair = (attacker, victim)
        ctx.affected = [attacker, victim]
        return
    s_v = float(route['s0'])
    s_a = s_v + float(gap)
    if s_a > route['total'] - 8.0:
        s_a = route['total'] - 8.0
        if s_a <= s_v + 5.0:
            ctx.record("opposite_fallback", why="前方车道长度不足，退回同车道反向布局")
            _fallback_same_lane()
            return
    # 对向车道横向偏移：用地图里方向相反的车道确定左右
    lat = -3.2
    try:
        rm = route['rm']
        c_v, t_v = rr.sample_polyline(route['pts'], s_v)
        h = np.array([t_v[0], 0.0, t_v[2]], dtype=np.float64)
        right = _ground_right(h)
        onc = _find_oncoming_lane(rm, ctx.tm.get_track_pose(victim, ctx.frames[0]))
        if onc is not None:
            Q = np.asarray(onc['pts'], dtype=np.float64)
            k = int(np.argmin(np.linalg.norm(Q[:, [0, 2]] - np.asarray(c_v)[[0, 2]], axis=1)))
            vec = Q[k] - np.asarray(c_v)
            lat = float(np.dot(vec[[0, 2]], right[[0, 2]]))
            lat = max(-4.2, min(4.2, lat))
            if abs(lat) < 1.5:
                lat = -3.2 if lat <= 0 else 3.2
    except Exception:  # noqa: BLE001
        pass
    v_speed = min(max(_speed_mps(ctx.tm, victim, ctx.frames[0], ctx.fps), 4.0),
                  max(4.0, float(route['rm'].speed_limit_mps(route['lane'])) * 0.75))
    a_speed = max(4.0, min(v_speed * 0.9, 16.0))
    nv = _route_write_sequence(ctx, victim, route, s_v, v_speed, lateral=0.0, backward=False)
    na = _route_write_sequence(ctx, attacker, route, s_a, a_speed, lateral=lat, backward=True)
    if nv < max(2, int(0.8 * len(ctx.frames))) or na < 2:
        ctx.record("opposite_fallback", why="对向路由覆盖率不足，退回同车道反向布局")
        _fallback_same_lane()
        return
    ctx.road_layout = True
    ctx.record("opposite_lane_layout", why="victim 沿本车道前进；attacker 在对向车道从前方迎面驶来",
               victim=int(victim), attacker=int(attacker), lane=route['lane'],
               gap_m=round(float(gap), 1), lateral_m=round(float(lat), 2),
               victim_speed_mps=round(float(v_speed), 2),
               attacker_speed_mps=round(float(a_speed), 2))
    ctx.sim = prim_pursue(ctx, attacker, victim, sev, victim_follow_track=True)
    ctx.collision_pair = (attacker, victim)
    ctx.affected = [attacker, victim]


def plan_tbone(ctx: _Ctx):
    s = ctx.sampling
    severity = _severity_scale(s, ctx.intensity)
    if ctx.roles.get("attacker") is None:
        raise ValueError("路口侧碰需要至少指定冲撞车")
    ctx.roles["attacker"] = int(ctx.roles["attacker"])
    ctx.roles["victim"] = ctx.ensure("victim", "attacker")
    attacker, victim = int(ctx.roles["attacker"]), int(ctx.roles["victim"])

    lateral = _sample_float(s, "lateral_offset_m", 0.0)
    rel_speed = _sample_float(s, "relative_speed_mps", 8.0) * severity
    gap = max(10.0, rel_speed * max(1.0, len(ctx.frames) / ctx.fps) * 0.45)
    base_speed = max(_speed_mps(ctx.tm, attacker, ctx.frames[0], ctx.fps), 3.0)

    crossed = _road_crossing_layout(ctx, attacker, victim, t_hit=max(1.0, min(2.4, gap / max(4.0, rel_speed))))
    if not crossed:
        ctx.record("layout_pair", why="侧碰：没有找到横穿支路，退回沿同一车道的斜向布局（纵向 gap、横向 lateral）",
                   gap_m=gap, lateral_m=lateral,
                   attacker_speed_mps=base_speed + rel_speed, victim_speed_mps=max(base_speed * 0.6, 2.0))
        prim_layout_pair(ctx, attacker, victim, gap, lateral, base_speed + rel_speed,
                         max(base_speed * 0.6, 2.0))
    ctx.record("pursue_collision", why="限加速度追击直至 OBB 侧碰（拦截点制导）",
               severity=severity)
    ctx.sim = prim_pursue(ctx, attacker, victim, severity,
                          victim_follow_track=bool(getattr(ctx, "road_layout", False)))
    if not (isinstance(ctx.sim, dict) and ctx.sim.get("collided")):
        ctx.record("retry_close", why="首次路口追击未接触，缩短到达时刻/压缩车距重试")
        crossed2 = _road_crossing_layout(ctx, attacker, victim, t_hit=0.7) if crossed else False
        if not crossed2:
            prim_layout_pair(ctx, attacker, victim, 8.0, lateral,
                             base_speed + rel_speed + 2.0,
                             max(base_speed * 0.6, 2.0))
        ctx.sim = prim_pursue(ctx, attacker, victim, severity,
                              victim_follow_track=bool(getattr(ctx, "road_layout", False)),
                              impact_frame=int(ctx.frames[int(0.65 * len(ctx.frames))]))
    ctx.collision_pair = (attacker, victim)
    ctx.affected = [attacker, victim]


def plan_lane_change(ctx: _Ctx):
    """变道加塞：cutter 从相邻车道强行并入 target 所在车道（前车加塞）→ 追尾/刮擦。

    做法（与 plan_rear_end 同源，但多一个"从邻道并进来"的横向过程）：
      1. 布局：cutter 位于 target **前方 gap** 处、**相邻车道**（横向 side*lane_off），
         两车各自匀速（cutter 略慢，让 target 逐渐逼近）——干净基轨迹，覆盖率 100%；
      2. 追击：让 target 追 cutter（`prim_pursue`），同时在仿真内部给 cutter 叠加一个
         **横向并入**偏移（`victim_lateral`，0 → -side*lane_off），即"加塞车挤进 target 车道"；
      3. 碰撞/险情由追击动力学自然产生（不再依赖原始噪声轨迹的偶然接近）。
    """
    s = ctx.sampling
    if ctx.roles.get("cutter") is None:
        raise ValueError("变道加塞需要指定加塞车")
    ctx.roles["cutter"] = int(ctx.roles["cutter"])
    ctx.roles["target"] = ctx.ensure("target", "cutter")
    cutter = int(ctx.roles["cutter"])
    target = int(ctx.roles["target"]) if ctx.roles.get("target") is not None else None

    prim_regularize(ctx, cutter)
    if target is not None:
        prim_regularize(ctx, target)
    if target is None or not ctx.enable_physics:
        ctx.affected = [cutter] if target is None else [cutter, target]
        ctx.collision_pair = (cutter, target)
        return

    f0 = ctx.frames[0]
    severity = _severity_scale(s, ctx.intensity)
    # 一条车道 ≈3.5m（按 intensity 缩放），限制在 2.4~5.0m
    lane_off = abs(_sample_float(s, "lateral_offset_m", 3.5 * ctx.intensity)) * severity
    lane_off = max(2.4, min(5.0, lane_off))
    gap = max(4.0, _sample_float(s, "initial_gap_m", 6.0))
    rel = max(1.2, _sample_float(s, "relative_speed_mps", 4.0)) * severity
    delay = max(0.0, _sample_float(s, "reaction_delay_s", 0.2))

    tgt_speed = max(_speed_mps(ctx.tm, target, f0, ctx.fps), 6.0)
    cut_speed = max(tgt_speed - rel, 2.5)

    # 切入方向：默认从 cutter 当前所在的一侧切入（几何决定），几何退化时取右侧
    right = _ground_right(_heading(ctx.tm, target, f0))
    pc = ctx.tm.get_track_pose(cutter, f0)
    pt = ctx.tm.get_track_pose(target, f0)
    side = 1.0
    if pc is not None and pt is not None:
        d = np.asarray(pc, dtype=np.float32)[:3, 3] - np.asarray(pt, dtype=np.float32)[:3, 3]
        d[1] = 0.0
        u = float(np.dot(d, right))
        if abs(u) >= 0.5:
            side = 1.0 if u > 0 else -1.0

    # 1) 布局：cutter 在 target 前方 gap、相邻车道
    ctx.record("layout_pair", why="加塞车在目标车前方 gap、相邻车道（横向 side*lane_off）",
               gap_m=gap, lateral_m=side * lane_off, target_speed_mps=tgt_speed, cutter_speed_mps=cut_speed)
    prim_layout_pair(ctx, target, cutter, gap, side * lane_off, tgt_speed, cut_speed)
    # 2) 追击 + 横向并入：target 追 cutter，cutter 同时挤进 target 车道
    ramp = (min(0.45, delay / max(0.1, len(ctx.frames) / ctx.fps)),
            min(0.95, delay / max(0.1, len(ctx.frames) / ctx.fps) + 0.5))
    ctx.record("pursue_collision", why="目标车追击的同时，加塞车横向并入目标车道（victim_lateral 叠加）",
               severity=severity, victim_lateral_m=-side * lane_off, lateral_ramp=[round(ramp[0], 3), round(ramp[1], 3)])
    ctx.sim = prim_pursue(ctx, target, cutter, severity,
                          victim_lateral=-side * lane_off, lateral_ramp=ramp,
                          victim_follow_track=bool(getattr(ctx, "road_layout", False)))
    ctx.affected = [cutter, target]
    ctx.collision_pair = (target, cutter)


def plan_stopped_lead(ctx: _Ctx):
    """停车排队追尾：前车在停车线/斑马线前静止，后车沿同一车道驶来追尾。

    这是最典型的“道路规则 + 事故”组合：前车不是随便停在路中间，而是停在
    高精地图的 stop_sign / crosswalk 锚点前；两车都在车道中心线上。
    """
    import road_rules as rr
    s = ctx.sampling
    if ctx.roles.get("attacker") is None and ctx.roles.get("victim") is None:
        raise ValueError("停车排队追尾至少需要指定肇事车或受害车")
    if ctx.roles.get("attacker") is None:
        ctx.roles["attacker"] = ctx.ensure("attacker", "victim")
    if ctx.roles.get("victim") is None:
        ctx.roles["victim"] = ctx.ensure("victim", "attacker")
    attacker, victim = int(ctx.roles["attacker"]), int(ctx.roles["victim"])
    gap = max(6.0, _sample_float(s, "initial_gap_m", 14.0))
    rel = max(2.0, _sample_float(s, "relative_speed_mps", 7.0)) * _severity_scale(s, ctx.intensity)
    route = _road_route_for(ctx, victim, need_m=max(120.0, gap + 90.0))
    if route is None:
        # 没有地图：退回原有追尾，但把前车速度设 0
        prim_layout_pair(ctx, attacker, victim, gap, 0.0, rel, 0.0)
        ctx.sim = prim_pursue(ctx, attacker, victim, 1.0,
                              victim_follow_track=bool(getattr(ctx, "road_layout", False)))
        ctx.collision_pair = (attacker, victim)
        ctx.affected = [attacker, victim]
        return
    VP = route['pts']
    s_v = None
    anchor_kind = None
    for a in (route['rm'].map.get('anchors') or []):
        if a.get('kind') not in ('stop_sign', 'crosswalk'):
            continue
        at = np.asarray(a.get('at') or [], dtype=np.float64)
        if at.size < 3:
            continue
        d = float(np.min(np.linalg.norm(VP[:, [0, 2]] - at[[0, 2]], axis=1)))
        if d > 6.0:
            continue
        sa = float(rr.project_arc(VP, at[[0, 2]]))
        if sa < route['s0'] + 5.0 or sa > route['total'] - 8.0:
            continue
        if s_v is None or sa < s_v:
            s_v, anchor_kind = sa, a.get('kind')
    if s_v is None:
        s_v = min(route['total'] - 12.0, route['s0'] + 18.0)
        anchor_kind = 'lane_hold'
    # 前车停在锚点前 ~3m（车头不压停车线）
    s_v = max(3.0, s_v - 3.0)
    s_a = s_v - gap
    if s_a < 2.0:
        s_v += (2.0 - s_a)
        s_a = 2.0
    dims_v = _get_dimensions(ctx.tm, victim)
    base_v = np.asarray(ctx.tm.get_track_pose(victim, ctx.frames[0]), dtype=np.float64)
    base_a = np.asarray(ctx.tm.get_track_pose(attacker, ctx.frames[0]), dtype=np.float64)
    dims_a = _get_dimensions(ctx.tm, attacker)
    dt = 1.0 / max(1e-6, float(ctx.fps))
    wv, wa = [], []
    for i, f in enumerate(ctx.frames):
        pv = _road_pose_at(ctx, route, s_v, base_v, dims_v)
        pa = _road_pose_at(ctx, route, s_a + float(rel) * dt * i, base_a, dims_a)
        if pv is not None:
            wv.append((int(f), pv))
        if pa is not None:
            wa.append((int(f), pa))
    if len(wv) < max(2, int(0.85 * len(ctx.frames))):
        raise ValueError("停车线布局失败：车辆不在可用车道范围内")
    _road_batch_write(ctx, victim, wv)
    _road_batch_write(ctx, attacker, wa)
    ctx.road_layout = True
    ctx.record("stop_line_layout", why="前车停在高精地图停车线/斑马线锚点前，后车沿同一车道驶来",
               victim=int(victim), attacker=int(attacker), anchor=str(anchor_kind),
               victim_arc_m=round(float(s_v), 1), attacker_gap_m=round(float(gap), 1),
               relative_speed_mps=round(float(rel), 2))
    ctx.record("pursue_collision", why="后车沿同一车道追击停在前车；前车保持静止",
               severity=1.0, relative_speed_mps=round(float(rel), 2),
               gap_m=round(float(gap), 2))
    # 前车是静止的：不要让 victim_follow_track 走“沿自己轨迹重放”，
    # 否则静止车偶发被自动朝向判成掉头（实测 yaw_rate 31 rad/s）。
    ctx.sim = prim_pursue(ctx, attacker, victim, 1.0,
                          victim_follow_track=False)
    if not (isinstance(ctx.sim, dict) and ctx.sim.get("collided")):
        ctx.record("retry_close", why="首次停车线追击未接触，压缩到 4m 车距重试")
        s_a2 = max(2.0, s_v - 4.0)
        wa2 = []
        for i, f in enumerate(ctx.frames):
            pa = _road_pose_at(ctx, route, s_a2 + (rel + 3.0) * dt * i, base_a, dims_a)
            if pa is not None:
                wa2.append((int(f), pa))
        if wa2:
            _road_batch_write(ctx, attacker, wa2)
        ctx.sim = prim_pursue(ctx, attacker, victim, 1.0,
                              victim_follow_track=False,
                              impact_frame=int(ctx.frames[int(0.65 * len(ctx.frames))]))
    ctx.collision_pair = (attacker, victim)
    ctx.affected = [attacker, victim]


def plan_hard_brake(ctx: _Ctx):
    s = ctx.sampling
    if ctx.roles.get("braker") is None:
        raise ValueError("紧急刹车需要指定急刹车辆")
    braker = int(ctx.roles["braker"])
    if ctx.tm.get_track_pose(braker, ctx.frames[0]) is None:
        raise ValueError("该帧无此车辆")
    begin_idx = min(len(ctx.frames) - 1, max(0, int(round(_sample_float(s, "reaction_delay_s", 0.0) * ctx.fps))))
    begin_frame = ctx.frames[begin_idx]
    decel = _sample_float(s, "brake_decel_mps2", 6.0) * _severity_scale(s, ctx.intensity)
    # 先用干净基轨迹铺满整段窗口（否则制动帧之前的原始噪声轨迹会拉爆动力学/覆盖率）
    prim_regularize(ctx, braker)
    ctx.record("regularize", why="把急刹车辆重写为匀速直线基轨迹（去掉原始检测噪声）", track=int(braker))
    ctx.record("brake_to_stop", why="从 begin_frame 起以 decel 减速（单参与者急刹风险）",
               decel_mps2=decel, begin_frame=int(begin_frame))
    prim_brake_to_stop(ctx, braker, decel, begin_frame)
    ctx.affected = [braker]


def plan_cut_out(ctx: _Ctx):
    """前车闪开露出前方静止障碍车。

    几何必须是"障碍车在**遮挡车正前方同车道**、遮挡车横向闪开"—— 否则遮挡车一闪开就会
    直接压到障碍车上（实测 bbox_penetration 不通过）。所以不再各自 `prim_regularize`
    保留原地位置，而是用 `prim_layout_pair` 把障碍车摆到遮挡车前方同车道、速度 0。
    """
    s = ctx.sampling
    if ctx.roles.get("blocker") is None:
        raise ValueError("该场景需要指定前方遮挡车")
    ctx.roles["blocker"] = int(ctx.roles["blocker"])
    ctx.roles["obstacle"] = ctx.ensure("obstacle", "blocker")
    blocker, obstacle = int(ctx.roles["blocker"]), int(ctx.roles["obstacle"])
    if blocker == obstacle:
        ctx.affected = [blocker]
        return

    lateral = max(2.5, _sample_float(s, "lateral_offset_m", 3.5 * ctx.intensity))
    delay = _sample_float(s, "reaction_delay_s", 0.3)
    shift_dur = 1.0
    gap = max(6.0, _sample_float(s, "initial_gap_m", 14.0))
    # 遮挡车：干净基轨迹；障碍车：摆在遮挡车**正前方同车道**、静止（速度 0）
    prim_regularize(ctx, blocker)
    blocker_speed = max(2.0, _speed_mps(ctx.tm, blocker, ctx.frames[0], ctx.fps))
    # 几何关键约束：闪开必须在"纵向追上障碍车"之前完成，否则遮挡车会直接压过障碍车
    # （实测 bbox_penetration 不通过）。所需纵向距离 = v * (延迟 + 横移时长) + 余量。
    need_gap = blocker_speed * (max(0.0, delay) + shift_dur) + 4.0
    gap = max(gap, need_gap)
    ctx.record("layout_pair", why="障碍车摆在遮挡车正前方同车道、静止；gap 保证闪开完成前纵向不追上",
               gap_m=gap, blocker_speed_mps=blocker_speed, obstacle_speed_mps=0.0)
    prim_layout_pair(ctx, blocker, obstacle, gap, 0.0, blocker_speed, 0.0)
    # 遮挡车横向闪开到相邻车道（沿它自己的右向量），露出前方障碍车
    ctx.record("lateral_shift", why="遮挡车在 delay 后横向闪开，露出前方静止障碍车",
               lateral_m=lateral, delay_s=delay, duration_s=shift_dur)
    prim_lateral_shift(ctx, blocker, lateral, delay_s=delay, duration=shift_dur)
    # 兜底：无论采样怎么组合，最终都保证两车包围盒不互穿（避免"压过去"的穿模画面）
    try:
        import corner_case as _cc
        _cc.separate_pair(ctx.tm, blocker, obstacle, ctx.frames,
                          dims_a=_get_dimensions(ctx.tm, blocker),
                          dims_v=_get_dimensions(ctx.tm, obstacle),
                          max_shift_per_frame=0.2, rounds=4)
    except Exception:  # noqa: BLE001
        pass
    ctx.affected = [blocker, obstacle]
    ctx.collision_pair = (blocker, obstacle)


def plan_pedestrian(ctx: _Ctx):
    s = ctx.sampling
    if ctx.roles.get("vehicle") is None:
        raise ValueError("行人横穿需要指定受影响车辆")
    vehicle = int(ctx.roles["vehicle"])
    prim_regularize(ctx, vehicle)          # 车辆先铺成干净基轨迹
    ctx.record("regularize", why="受影响车辆重写为匀速直线基轨迹（消除检测噪声）", track=int(vehicle))
    ped_speed = _sample_float(s, "pedestrian_speed_mps", 1.6 * max(0.6, ctx.intensity))
    sampled_intensity = max(0.3, ped_speed / 1.6) * _severity_scale(s, 1.0)
    pedestrian = ctx.roles.get("pedestrian")
    if pedestrian is None:
        pedestrian = _make_intercepting_pedestrian(ctx.tm, vehicle, ctx.frames, ctx.fps, sampled_intensity)
        ctx.synth.append(int(pedestrian))
        ctx.record("spawn_pedestrian", why="按车辆轨迹的拦截点合成一名横穿行人",
                   pedestrian_speed_mps=round(float(ped_speed), 3),
                   track=int(pedestrian))
    else:
        _retarget_pedestrian(ctx.tm, pedestrian, vehicle, ctx.frames, ctx.fps, sampled_intensity)
        ctx.record("retarget_pedestrian", why="把已有行人重定向到与车辆轨迹相交的拦截点",
                   pedestrian_speed_mps=round(float(ped_speed), 3), track=int(pedestrian))
    collided = _simulate_pedestrian(ctx.tm, vehicle, pedestrian, ctx.frames, ctx.fps, sampled_intensity)
    ctx.record("pedestrian_collision", why="按行人-车辆 OBB 接触推进并生成碰撞/近失结果",
               collided=bool(collided.get("collided")) if isinstance(collided, dict) else None)
    ctx.roles["pedestrian"] = int(pedestrian)
    ctx.sim = collided if isinstance(collided, dict) else None
    ctx.collision_pair = (vehicle, int(pedestrian))
    ctx.affected = [vehicle, int(pedestrian)]


def plan_chain(ctx: _Ctx):
    """三车连环追尾：rear -> middle -> lead。"""
    s = ctx.sampling
    lead, middle, rear, synth = _ensure_chain_roles(ctx.tm, ctx.roles, ctx.frames, ctx.fps, ctx.intensity)
    ctx.synth.extend(int(t) for t in synth)
    delay = _sample_float(s, "reaction_delay_s", 0.4)
    lead_decel = _sample_float(s, "lead_brake_decel_mps2", 6.0)
    gap = _sample_float(s, "initial_gap_m", 8.0)
    rel = _sample_float(s, "relative_speed_mps", 6.0)
    # 三车必须在同一车道前后排队；否则“后车追中车、中车追前车”会变成跨车道乱撞。
    convoy = prim_road_convoy(ctx, lead, middle, rear, gap1=gap, gap2=gap * 1.1,
                              lead_speed=max(_speed_mps(ctx.tm, lead, ctx.frames[0], ctx.fps), 3.0),
                              middle_speed=max(_speed_mps(ctx.tm, middle, ctx.frames[0], ctx.fps), 3.0),
                              rear_speed=max(_speed_mps(ctx.tm, rear, ctx.frames[0], ctx.fps), 3.0))
    if not convoy:
        for _t in (lead, middle, rear):
            prim_regularize(ctx, _t)
    stop_idx = min(len(ctx.frames) - 1, max(1, int(round(delay * ctx.fps))))
    stop_frame = ctx.frames[stop_idx]
    ctx.record("regularize", why="三车各自重写为匀速直线基轨迹（去掉原始检测噪声）",
               tracks=[int(lead), int(middle), int(rear)])
    ctx.record("brake_to_stop", why="前车在 delay 后制动，触发中车/后车的连锁反应",
               decel_mps2=round(lead_decel, 3), begin_frame=int(stop_frame))
    ctx.record("pursue_collision", why="后车按 gap/relative_speed 追击中车，中车再追前车",
               gap_m=round(gap, 3), relative_speed_mps=round(rel, 3))
    prim_brake_track_after(ctx, lead, stop_frame,
                           severity=max(0.6, lead_decel / 6.0))
    sim1 = prim_pursue(ctx, rear, middle, 1.0,
                       victim_follow_track=bool(getattr(ctx, "road_layout", False)))
    sim2 = prim_pursue(ctx, middle, lead, 0.9,
                       victim_follow_track=bool(getattr(ctx, "road_layout", False)))
    ctx.affected = [int(lead), int(middle), int(rear)]
    ctx.collision_pair = (int(middle), int(lead))
    ctx.sim = sim2 if (sim2 or {}).get("collided") else sim1


def plan_cutin_brake(ctx: _Ctx):
    """加塞急刹追尾：cutter 从相邻车道并入目标车前方 → target 急刹 → follower 追尾。

    关键：**目标车只被一次追击仿真改写**；cutter 只做"布局 + 横向并入"，不参与追击。
    """
    s = ctx.sampling
    cutter, target, follower, synth = _ensure_cutin_roles(ctx.tm, ctx.roles, ctx.frames, ctx.fps, ctx.intensity)
    ctx.synth.extend(int(t) for t in synth)
    for _t in (cutter, target, follower):
        prim_regularize(ctx, _t)

    f0 = ctx.frames[0]
    dims_t = _get_dimensions(ctx.tm, target)
    dims_c = _get_dimensions(ctx.tm, cutter)
    gap = dims_t[2] / 2.0 + dims_c[2] / 2.0 + 5.0      # 插到目标车前方（留出安全间距）
    tgt_speed = max(_speed_mps(ctx.tm, target, f0, ctx.fps), 2.0)
    rel = max(0.5, _sample_float(s, "relative_speed_mps", 3.0))
    cut_speed = max(1.5, tgt_speed - rel)
    delay = max(0.0, _sample_float(s, "reaction_delay_s", 0.15))
    brake_decel = _sample_float(s, "brake_decel_mps2", 6.0)
    lane_off = max(2.4, _sample_float(s, "lateral_offset_m", 3.5 * ctx.intensity))
    # 1) 布局：cutter 在 target 前方 gap 处（同车道、干净基轨迹）
    ctx.record("layout_pair", why="加塞车插到目标车前方 gap，目标车速度恒定",
               gap_m=round(gap, 3), target_speed_mps=round(tgt_speed, 3),
               cutter_speed_mps=round(cut_speed, 3))
    prim_layout_pair(ctx, target, cutter, gap, 0.0, tgt_speed, cut_speed)
    # 1.5) 后车必须真正排在目标车后面：layout_pair(target,cutter) 会移动 target，
    # 若不同步挪 follower，它可能仍停在旧位置并与 target 初始重叠（bbox_penetration 随机超限）。
    try:
        import road_rules as _rr
        _route = _road_route_for(ctx, target, need_m=140.0)
        if _route is not None:
            _tc = np.asarray(ctx.tm.get_track_pose(target, f0), dtype=np.float64)[:3, 3]
            st = float(_rr.project_arc(_route['pts'], _tc[[0, 2]]))
            gap_f = max(8.0, float(_get_dimensions(ctx.tm, target)[2])
                        + float(_get_dimensions(ctx.tm, follower)[2]) + 4.0)
            sf = st - gap_f
            if sf > 2.0:
                fs = max(_speed_mps(ctx.tm, follower, f0, ctx.fps), tgt_speed * 0.9)
                _route_write_sequence(ctx, follower, _route, sf, fs)
                ctx.record("road_follow_layout", why="后车沿目标车同一车道排到 gap_f 后方",
                           follower=int(follower), target=int(target),
                           gap_f_m=round(float(gap_f), 2))
    except Exception:  # noqa: BLE001
        pass

    # 2) 并入目标车道：横向量从"相邻车道"渐变到 0
    right = _ground_right(_heading(ctx.tm, target, f0))
    ctx.record("lateral_shift", why="加塞车在 delay 后从相邻车道并入目标车道",
               lateral_m=round(lane_off, 3), delay_s=round(delay, 3), duration_s=0.7)
    prim_lateral_sweep(ctx, cutter, -lane_off, 0.0, delay_s=delay, duration=0.7, direction=right)
    # 3) 目标车急刹 + 后车追尾（制动在追击仿真内部）
    brake_frac = min(0.8, 0.35 + delay)
    brake_frame = ctx.frames[int(len(ctx.frames) * brake_frac)]
    ctx.record("pursue_collision", why="目标车急刹，后车按原有跟车距离追尾",
               brake_decel_mps2=round(brake_decel, 3), brake_frame=int(brake_frame))
    ctx.sim = prim_pursue(ctx, follower, target, 1.0,
                          victim_brake_decel=brake_decel, victim_brake_frame=brake_frame)
    if not (isinstance(ctx.sim, dict) and ctx.sim.get("collided")):
        ctx.record("retry_close", why="后车首次没追上目标车，压缩到 5m 跟车距离重试")
        prim_layout_pair(ctx, follower, target, 5.0, 0.0,
                         max(tgt_speed + 2.0, _speed_mps(ctx.tm, follower, f0, ctx.fps)),
                         max(2.0, tgt_speed - 1.0))
        ctx.sim = prim_pursue(ctx, follower, target, 1.0,
                              victim_brake_decel=brake_decel,
                              victim_brake_frame=brake_frame,
                              impact_frame=int(ctx.frames[int(0.7 * len(ctx.frames))]))
    # 追尾后 follower/target 可能仍贴得过深：加大分离步长再兜底一次。
    try:
        import corner_case as _cc2
        _cf = (ctx.sim or {}).get("collision_frame") if isinstance(ctx.sim, dict) else None
        _cc2.separate_pair(ctx.tm, int(follower), int(target), ctx.frames,
                           dims_a=_get_dimensions(ctx.tm, int(follower)),
                           dims_v=_get_dimensions(ctx.tm, int(target)),
                           max_shift_per_frame=0.5, rounds=8,
                           from_frame=(int(_cf) if _cf is not None else None))
    except Exception:  # noqa: BLE001
        pass

    # 三车互相之间做一次防穿模：只分离 follower/target 不够，cutter 并入后
    # 也可能与 target 重叠，quality 的 bbox_penetration 会随机超 1m。
    try:
        import corner_case as _cc
        for _a, _b in ((int(cutter), int(target)), (int(follower), int(target)),
                       (int(cutter), int(follower))):
            _cc.separate_pair(ctx.tm, _a, _b, ctx.frames,
                              dims_a=_get_dimensions(ctx.tm, _a),
                              dims_v=_get_dimensions(ctx.tm, _b),
                              max_shift_per_frame=0.15, rounds=4)
    except Exception:  # noqa: BLE001
        pass
    ctx.affected = [int(cutter), int(target), int(follower)]
    ctx.collision_pair = (int(follower), int(target))


def plan_natural_conflict(ctx: _Ctx):
    """自然冲突：保留两车原轨迹（a 左转还是左转、b 直行还是直行），只调时序/速度制造
    或避免冲突 —— 不再套模板把轨迹拉直。

    roles: ego（保留轨迹的主车）/ other（冲突车，可自动找）
    参数：outcome=collide|near_miss|avoid, time_gap_s, adjust=auto|ego|other, ego_brake_decel_mps2
    """
    import natural_conflict as nc
    s = ctx.sampling
    if ctx.roles.get("ego") is None:
        raise ValueError("自然冲突需要指定 ego（保留轨迹的那辆）")
    ego = int(ctx.roles["ego"])
    other = ctx.roles.get("other")
    if other is None:
        other = _pick_conflicting_track(ctx.tm, ego, ctx.frames, ctx.fps)
        if other is None:
            raise ValueError("找不到与 ego 轨迹交汇的其它车辆（可显式指定 other，或用模板化场景）")
        ctx.roles["other"] = int(other)
    other = int(other)

    outcome = s.get("outcome", "collide")
    time_gap = _sample_float(s, "time_gap_s", 0.4)
    adjust = s.get("adjust", "auto")
    brake = _sample_float(s, "ego_brake_decel_mps2", 6.0)

    res = nc.generate_natural_conflict(
        ctx.tm, ego, other, ctx.frames, ctx.fps,
        outcome=outcome, time_gap_s=time_gap, adjust=adjust, ego_brake_decel=brake)
    ctx.record("natural_conflict", why="保留两车原始轨迹形状，只调时序/速度制造或避免冲突",
               outcome=str(outcome), time_gap_s=round(float(time_gap), 3),
               adjust=str(adjust), ego_brake_decel_mps2=round(float(brake), 3),
               ok=bool(res.get("ok")))
    if not res.get("ok"):
        # 造不出冲突时直接失败，交给批量记为"该场景无法生成"，绝不输出"没事件 + 轨迹乱"的废场景
        raise ValueError("自然冲突生成失败：%s" % res.get("reason", "未知原因"))

    ctx.affected = [ego, other]
    ctx.collision_pair = (ego, other)
    ca = res.get("collision_analysis") or {}
    if ca:
        ctx.sim = {"collided": bool(ca.get("collided")),
                   "collision_frame": ca.get("collision_frame"),
                   "frames": list(ctx.frames), "fps": float(ctx.fps),
                   "attacker": int(ego), "victim": int(other),
                   "dims_a": _get_dimensions(ctx.tm, ego),
                   "dims_v": _get_dimensions(ctx.tm, other)}
    ctx.natural = res


def _pick_conflicting_track(tm, ego, frames, fps):
    """找一条与 ego 轨迹**交汇**的其它真实车辆（用于自然冲突的 other 角色）。"""
    import natural_conflict as nc
    path_ego = nc.extract_path(tm, ego, frames, fps)
    if not path_ego.get("valid"):
        return None
    best, best_dist = None, None
    skip = {int(ego)}
    skip |= set(getattr(tm, "track_deleted", set()) or set())
    skip |= set(getattr(tm, "track_replaced", set()) or set())
    skip |= set(getattr(tm, "synthetic_tracks", {}) or {})
    for tid in list(getattr(tm, "track_to_frames", {}) or {}):
        if int(tid) in skip:
            continue
        p = nc.extract_path(tm, tid, frames, fps)
        if not p.get("valid"):
            continue
        ap = nc._closest_approach(path_ego, p)
        if ap is None:
            continue
        if best_dist is None or ap["dist"] < best_dist:
            best, best_dist = int(tid), ap["dist"]
    return best if (best is not None and best_dist is not None
                    and best_dist <= nc.CONFLICT_MAX_DIST) else None


def plan_occluded_ped(ctx: _Ctx):
    """遮挡行人横穿追尾：vehicle / pedestrian / follower。"""
    s = ctx.sampling
    vehicle, pedestrian, follower, synth = _ensure_occluded_roles(ctx.tm, ctx.roles, ctx.frames, ctx.fps, ctx.intensity)
    ctx.synth.extend(int(t) for t in synth)
    for _t in (vehicle, follower):
        prim_regularize(ctx, _t)
    ped_speed = _sample_float(s, "pedestrian_speed_mps", 1.6)
    delay = max(0.0, _sample_float(s, "reaction_delay_s", 0.3))
    gap = max(3.0, _sample_float(s, "initial_gap_m", 8.0))
    ped_intensity = max(0.3, ped_speed / 1.6) * _severity_scale(s, 1.0)
    ctx.record("regularize", why="前车/后车铺成匀速直线基轨迹", tracks=[int(vehicle), int(follower)])
    ctx.record("occluded_pedestrian", why="行人从遮挡后出现并与前车相交；后车按 gap 跟车",
               pedestrian_speed_mps=round(float(ped_speed), 3), follower_gap_m=round(float(gap), 3),
               reaction_delay_s=round(float(delay), 3))
    ped_sim = _simulate_pedestrian(ctx.tm, vehicle, pedestrian, ctx.frames, ctx.fps, ped_intensity)
    collision_frame = ped_sim.get("collision_frame") if isinstance(ped_sim, dict) else None
    if collision_frame is None:
        collision_frame = ctx.frames[int(len(ctx.frames) * 0.55)]
    ctx.record("brake_to_stop", why="前车在行人碰撞帧附近制动，触发后车追尾",
               begin_frame=int(collision_frame), severity=1.35)
    prim_brake_track_after(ctx, vehicle, collision_frame, severity=1.35)
    rear_sim = prim_pursue(ctx, follower, vehicle, 1.0)
    ctx.record("pursue_collision", why="后车追击前车，形成二次追尾",
               collided=bool((rear_sim or {}).get("collided")))
    ctx.affected = [int(vehicle), int(pedestrian), int(follower)]
    ctx.collision_pair = (int(follower), int(vehicle))
    ctx.sim = rear_sim if (rear_sim or {}).get("collided") else ped_sim


# ==================== 执行入口 ====================

SCENARIO_PLANS = {
    "rear-end": plan_rear_end,
    "stopped-lead-rear-end": plan_stopped_lead,
    "head-on": plan_head_on,
    "opposite-lane-headon": plan_opposite_headon,
    "intersection-tbone": plan_tbone,
    "lane-change-cutin": plan_lane_change,
    "hard-brake": plan_hard_brake,
    "cut-out-reveal": plan_cut_out,
    "pedestrian-crossing": plan_pedestrian,
    "chain-reaction-rear-end": plan_chain,
    "cutin-brake-pileup": plan_cutin_brake,
    "occluded-pedestrian-pileup": plan_occluded_ped,
    "natural-conflict": plan_natural_conflict,
}


def execute(tm, scenario_type, roles, frames, fps, intensity, enable_physics, sampling):
    """执行某个场景计划，返回 (affected, synthesized, collision_pair, sim_result)。"""
    plan = SCENARIO_PLANS.get(scenario_type)
    if plan is None:
        return None  # 未迁移到引擎的场景，交由调用方走旧 _gen_*
    ctx = _Ctx(tm, scenario_type, roles, frames, fps, intensity, enable_physics, sampling)
    plan(ctx)
    return ctx.finish()
