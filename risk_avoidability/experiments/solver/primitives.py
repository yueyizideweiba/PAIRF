# -*- coding: utf-8 -*-
"""物理原语（Stage 3）：白盒动力学 rollout + OBB-SAT 接触检查。

复用 `phase_zones` 里已经被 A17/T2 钉住的物理量（能力包络、摩擦圆、SAT 接触判定），
但**只复用函数，不复用它的求解顺序**：
  * 纵向：反应段（保持原速）→ jerk 建立段 → 平台制动；
  * 横向：由所需净空反解平滑横移，横向加速度受摩擦圆剩余量约束；
  * 每个动作都用同一个 `rollout()` 采样，接触检查统一走 `_contact_pred`。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..scene_contract import TrackState

PRIMITIVE_VERSION = "white-box-primitives/1.0.0"


def _pz():
    import phase_zones
    return phase_zones


def pose_from_xz_yaw(x: float, z: float, yaw: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    m[0, 3], m[2, 3] = float(x), float(z)
    return m


def yaw_of_motion(prev_xy: Sequence[float], cur_xy: Sequence[float], default: float = 0.0
                  ) -> float:
    dx = float(cur_xy[0]) - float(prev_xy[0])
    dz = float(cur_xy[1]) - float(prev_xy[1])
    if math.hypot(dx, dz) < 1e-9:
        return float(default)
    return math.atan2(dx, dz)


def friction_lat_cap(a_long: float, params: Dict[str, Any]) -> float:
    """摩擦圆剩余横向能力：sqrt((μg)² − a_x²)，再与车辆横向上限取小。"""
    p = params or {}
    mu = float(p.get("mu", 0.8))
    g = 9.81
    cap_lat = float(p.get("cap_lat_mps2", 7.75))
    remain = (mu * g) ** 2 - max(0.0, float(a_long)) ** 2
    if remain <= 0:
        return 0.0
    return float(min(cap_lat, math.sqrt(remain)))


def rollout(pose0: np.ndarray, vel0: Sequence[float], action, horizon_s: float,
            dt: float, params: Dict[str, Any],
            dims: Sequence[float] = (2.0, 1.6, 4.5)) -> Dict[str, Any]:
    """按固定动作推演主车；返回逐帧位姿与诊断（供 OBB-SAT 使用）。

    退化处理：`v=0` 时横向 yaw_rate 用 `a_lat/1.0` 兜底，避免除零。
    """
    horizon_s = float(horizon_s)
    dt = float(dt)
    n = int(max(1, round(horizon_s / dt)))
    m0 = np.asarray(pose0, dtype=np.float64)
    px, pz = float(m0[0, 3]), float(m0[2, 3])
    vx, vz = float(vel0[0]), float(vel0[2])
    speed = math.hypot(vx, vz)
    yaw = math.atan2(vx, vz) if speed > 1e-6 else math.atan2(m0[0, 2], m0[2, 2])
    a_target = max(0.0, float(getattr(action, "a_long", 0.0)))
    t_r = max(0.0, float(getattr(action, "t_react", 0.7)))
    jerk = max(1e-3, float(getattr(action, "jerk", 20.0)))
    y_target = float(getattr(action, "y_lat", 0.0))
    dur = max(1e-3, float(getattr(action, "duration", 1.2)))
    lat_cap = friction_lat_cap(a_target, params)
    poses, lats, longs, speeds, lats_a = [], [], [], [], []
    # 固定航向系：纵向沿初始前向推进，横向沿初始左向平移，避免"速度方向反馈"导致螺旋
    yaw0 = yaw
    fwd = np.array([math.sin(yaw0), math.cos(yaw0)], dtype=np.float64)
    left = np.array([math.cos(yaw0), -math.sin(yaw0)], dtype=np.float64)
    ox, oz = px, pz
    s_dist = 0.0
    y_off = 0.0
    vy = 0.0
    y_eff = math.copysign(min(abs(y_target), 0.25 * lat_cap * dur * dur), y_target) \
        if abs(y_target) > 1e-9 else 0.0
    vy_prev = 0.0
    for i in range(1, n + 1):
        t = i * dt
        a_x = 0.0
        if t > t_r:
            a_x = min(a_target, jerk * (t - t_r))
        # 三角速度剖面（解析）：反应段结束后才开始横移，t_lat=0..dur。
        # 反应时间对制动和转向必须同等生效，否则横向规避会被提前 t_r 秒完成。
        t_lat = max(0.0, t - t_r)
        if abs(y_eff) > 1e-9 and t_lat <= dur:
            u = min(1.0, t_lat / dur)
            y_off = y_eff * (2.0 * u * u if u < 0.5 else 1.0 - 2.0 * (1.0 - u) ** 2)
            vy = 4.0 * y_eff * (u if u < 0.5 else (1.0 - u)) / dur
        elif abs(y_eff) > 1e-9:
            y_off, vy = y_eff, 0.0
        else:
            y_off, vy = 0.0, 0.0
        v_new = max(0.0, speed - a_x * dt)
        s_dist += v_new * dt
        pxy = np.array([ox, oz]) + s_dist * fwd + y_off * left
        px, pz = float(pxy[0]), float(pxy[1])
        dyaw = math.atan2(vy, max(1.0, v_new))
        dyaw = max(-0.44, min(0.44, dyaw))
        speed = v_new
        poses.append(pose_from_xz_yaw(px, pz, yaw0 + dyaw))
        speeds.append(float(speed))
        lats_a.append(float((vy - vy_prev) / max(1e-9, dt)) if i > 1 else 0.0)
        vy_prev = vy
        lats.append(float(y_off))
        longs.append(float(a_x))
    return {"poses": poses, "dims": list(dims), "yaw": yaw, "speed_end": speed,
            "speeds": speeds, "a_lat_profile": lats_a,
            "lateral_done": float(y_off), "a_long_cmd": a_target,
            "a_long_profile": longs, "lat_cap": lat_cap,
            "primitive_version": PRIMITIVE_VERSION}


def contacts_with(ego_poses: Sequence[np.ndarray], dims_ego: Sequence[float],
                  other_xy: Sequence[Sequence[float]], dims_other: Sequence[float],
                  dt: float, horizon_s: float) -> Dict[str, Any]:
    """固定动作的 ego 轨迹 vs 一条轨迹假设：逐帧 OBB-SAT，返回首次接触时刻。"""
    pz = _pz()
    n = min(len(ego_poses), len(other_xy))
    first = None
    for i in range(n):
        o = np.asarray(other_xy[i], dtype=np.float64)
        j = max(0, i - 1)
        oyaw = yaw_of_motion(other_xy[j], o, default=0.0) if i > 0 else 0.0
        po = pose_from_xz_yaw(float(o[0]), float(o[1]), oyaw)
        if pz._contact_pred(ego_poses[i], list(dims_ego), po, list(dims_other)):
            first = (i + 1) * float(dt)
            break
    return {"contact": first is not None, "first_contact_s": first,
            "first_index": None if first is None else int(round(first / float(dt))) - 1,
            "n_checked": n, "primitive_version": PRIMITIVE_VERSION}


def current_contact(state_ego: TrackState, other: TrackState) -> bool:
    """当前帧是否已接触（impact 优先判定）。"""
    pz = _pz()
    pe = pose_from_xz_yaw(state_ego.position[0], state_ego.position[1], state_ego.yaw)
    po = pose_from_xz_yaw(other.position[0], other.position[1], other.yaw)
    return bool(pz._contact_pred(pe, list(state_ego.dimensions), po,
                                 list(other.dimensions)))


FOOTPRINT_VERSION = "footprint-2p5d/1.0.0"


def footprint_2p5d(state: TrackState) -> Dict[str, Any]:
    """当前帧 2.5D footprint：地面多边形 + 高度区间。

    LevelX 只有尺寸没有重建网格，所以 `source` 明确写 `dims_2p5d`；有碰撞网格的
    Studio 链路会把它换成 `mesh`，但下游接口（poly/z_range）不变。
    """
    from ..scene_contract import obb_corners
    poly = obb_corners(state.position, float(state.yaw), state.dimensions)
    h = float(state.dimensions[1])
    return {"schema_version": FOOTPRINT_VERSION,
            "poly": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in poly],
            "z_range": [0.0, round(h, 4)],
            "dims": [round(float(x), 4) for x in state.dimensions],
            "source": "dims_2p5d", "track_id": int(state.track_id),
            "frame": int(state.frame)}


def contact_2p5d(a: TrackState, b: TrackState) -> bool:
    """2.5D 接触：地面多边形相交 **且** 高度区间重叠（当前帧用）。"""
    fa, fb = footprint_2p5d(a), footprint_2p5d(b)
    if fa["z_range"][0] >= fb["z_range"][1] - 1e-6 or \
            fb["z_range"][0] >= fa["z_range"][1] - 1e-6:
        return False
    return bool(current_contact(a, b))


def obb_gap(a_pos, a_yaw: float, a_dims, b_pos, b_yaw: float, b_dims) -> float:
    """两 OBB 沿中心连线的净距（支持半径口径），侧向并排不会出现负值。

    `dims=[W,H,L]`；返回值 <=0 表示沿该方向的投影已重叠，实际是否接触仍由
    OBB-SAT `_contact_pred` 判定。用于 GT 风险标签/阈值基线，替代“中心距−半车长”
    这个把侧向并排误判成负 gap 的纵向代理。
    """
    dx = float(b_pos[0]) - float(a_pos[0])
    dz = float(b_pos[1]) - float(a_pos[1])
    d = math.hypot(dx, dz)
    if d < 1e-9:
        return -1.0
    u = np.array([dx / d, dz / d], dtype=np.float64)

    def support(pos, yaw, dims):
        fwd = np.array([math.sin(yaw), math.cos(yaw)], dtype=np.float64)
        lat = np.array([math.cos(yaw), -math.sin(yaw)], dtype=np.float64)
        hl = 0.5 * float(dims[2])
        hw = 0.5 * float(dims[0])
        return hl * abs(float(u @ fwd)) + hw * abs(float(u @ lat))

    return float(d - support(a_pos, a_yaw, a_dims) - support(b_pos, b_yaw, b_dims))
