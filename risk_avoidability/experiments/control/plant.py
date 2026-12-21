# -*- coding: utf-8 -*-
"""执行器（Stage 6）：与求解器**同一套**白盒动力学，逐帧只执行第一步。

关键点（本轮修复）：动作状态必须跨帧携带。求解器的 `rollout` 是“从动作开始
t=0 到 horizon”的一次积分；如果执行器每帧重新调用一次 `rollout(horizon=dt)`，
`t=dt < t_react` 永远成立，纵向就永远不会制动，横向也会每帧从 0 叠加。
这里显式保存 `action_id / action_elapsed / lateral_done`，只在动作切换时重置。
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..solver.primitives import pose_from_xz_yaw

PLANT_VERSION = "execution-plant/1.1.0"


@dataclass
class EgoState:
    x: float = 0.0
    z: float = 0.0
    speed: float = 0.0
    yaw: float = 0.0
    a_long: float = 0.0
    a_lat: float = 0.0
    dims: Tuple[float, float, float] = (2.0, 1.6, 4.5)
    # 动作连续性（跨帧执行同一动作时使用）
    action_id: Optional[str] = None
    action_elapsed: float = 0.0
    lateral_done: float = 0.0
    action_yaw: Optional[float] = None      # 动作起始航向（固定航向系，和 solver 一致）
    response_elapsed: float = 0.0           # 从首次“响应动作”开始累计，不随换动作重置

    def pose(self) -> np.ndarray:
        return pose_from_xz_yaw(self.x, self.z, self.yaw)

    def to_dict(self) -> Dict[str, Any]:
        return {"x": round(self.x, 4), "z": round(self.z, 4),
                "speed": round(self.speed, 4), "yaw": round(self.yaw, 5),
                "a_long": round(self.a_long, 4), "a_lat": round(self.a_lat, 4),
                "dims": [float(v) for v in self.dims],
                "action_id": self.action_id,
                "action_elapsed": round(float(self.action_elapsed), 4),
                "lateral_done": round(float(self.lateral_done), 4),
                "action_yaw": (None if self.action_yaw is None
                               else round(float(self.action_yaw), 5)),
                "response_elapsed": round(float(self.response_elapsed), 4)}


def friction_utilization(a_long: float, a_lat: float, mu: float = 0.8) -> float:
    g = 9.81
    return float(math.hypot(float(a_long) / (mu * g), float(a_lat) / (mu * g)))


def _lat_profile(action, a_long: float, t: float, p: Dict[str, Any],
                 reaction_delay: Optional[float] = None) -> Tuple[float, float]:
    """求解器同款三角速度剖面：返回 (横向位移 y, 横向速度 vy)，t 从动作开始算。"""
    y_target = float(getattr(action, "y_lat", 0.0))
    if abs(y_target) <= 1e-12:
        return 0.0, 0.0
    dur = max(1e-3, float(getattr(action, "duration", 1.2)))
    delay = (float(getattr(action, "t_react", 0.7)) if reaction_delay is None
             else float(reaction_delay))
    t = max(0.0, float(t) - max(0.0, delay))
    from ..solver.primitives import friction_lat_cap
    lat_cap = friction_lat_cap(a_long, p)
    y_eff = math.copysign(min(abs(y_target), 0.25 * lat_cap * dur * dur), y_target)
    if t <= 0.0:
        return 0.0, 0.0
    if t >= dur:
        return float(y_eff), 0.0
    u = t / dur
    if u < 0.5:
        return float(y_eff * 2.0 * u * u), float(4.0 * y_eff * u / dur)
    return float(y_eff * (1.0 - 2.0 * (1.0 - u) ** 2)), float(4.0 * y_eff * (1.0 - u) / dur)


def _long_accel(action, a_long: float, t: float) -> float:
    t_r = max(0.0, float(getattr(action, "t_react", 0.7)))
    jerk = max(1e-3, float(getattr(action, "jerk", 20.0)))
    if t <= t_r:
        return 0.0
    return float(min(max(0.0, a_long), jerk * (t - t_r)))


def _yaw_offset(vy: float, speed: float) -> float:
    """车身相对运动方向的偏航角（与 solver.rollout 的 dyaw 同口径，限幅 ±0.44）。"""
    dyaw = math.atan2(float(vy), max(1.0, float(speed)))
    return float(max(-0.44, min(0.44, dyaw)))


def step(state: EgoState, action, dt: float, params: Dict[str, Any],
         delay_s: float = 0.0, prev_action=None) -> Dict[str, Any]:
    """执行一个 `dt` 区间；同一 action_id 连续调用会累计动作时间与横向进度。"""
    p = dict(params or {})
    dt = float(dt)
    mu = float(p.get("mu", 0.8))
    jerk_max = float(p.get("jerk_mps3", 20.0))
    act = action
    mu_g = max(1e-6, mu * 9.81)
    clamped = False
    if float(act.a_long) > mu_g:
        act = dataclasses.replace(act, a_long=mu_g * 0.999)
        clamped = True
    if float(delay_s) > 0:
        act = dataclasses.replace(act, t_react=float(act.t_react) + float(delay_s))

    # 同一动作：横向剖面从上次进度继续；动作切换：新动作从 t=0 重新开始。
    same = (state.action_id is not None
            and str(state.action_id) == str(getattr(act, "action_id", None)))
    # 反应时间不能随每帧重选动作而重置：MPC 每 0.04 s 可能换一个 u，
    # 但只要仍在“响应”（制动/转向），反应时钟必须继续累计到 t_react。
    active = (float(act.a_long) > 1e-9) or (abs(float(act.y_lat)) > 1e-9)
    resp0 = float(state.response_elapsed) if active else 0.0
    t_r = max(0.0, float(act.t_react))
    remaining_delay = max(0.0, t_r - resp0)
    t0 = float(state.action_elapsed) if same else 0.0
    t1 = t0 + dt
    lat0 = float(state.lateral_done) if same else 0.0

    a_cmd = _long_accel(act, float(act.a_long), resp0 + dt)
    # 动作每帧可能切换，但执行器必须遵守 jerk 上限，不能从 0 瞬间跳到 5.8 m/s²。
    step_a = jerk_max * dt
    if a_cmd >= float(state.a_long):
        a_x = min(a_cmd, float(state.a_long) + step_a)
    else:
        a_x = max(a_cmd, float(state.a_long) - step_a)
    a_x = max(0.0, float(a_x))
    v_new = max(0.0, float(state.speed) - a_x * dt)
    s_step = v_new * dt
    # 同一动作：action_elapsed 从响应开始累计，横向延迟直接用 t_r；
    # 动作切换：action_elapsed 重置，延迟取“响应开始后还剩多少反应时间”。
    lat_delay = t_r if same else remaining_delay
    y0, vy0 = _lat_profile(act, float(act.a_long), t0, p, lat_delay)
    y1, vy1 = _lat_profile(act, float(act.a_long), t1, p, lat_delay)
    # 三角剖面单调增到 y_eff 后保持；same 动作的累计量应正好等于 y0。
    dy = y1 - lat0

    # 位移始终沿动作起始航向（与 solver 的固定航向系一致）；车身 yaw 单独叠加，
    # 否则“转弯 + 沿新航向前进”会把 2.2 m 横移积分成 4 m+。
    base_yaw = (float(state.action_yaw) if same and state.action_yaw is not None
                else float(state.yaw))
    fwd = np.array([math.sin(base_yaw), math.cos(base_yaw)], dtype=np.float64)
    left = np.array([math.cos(base_yaw), -math.sin(base_yaw)], dtype=np.float64)
    pxy = np.array([float(state.x), float(state.z)]) + s_step * fwd + dy * left
    x, z = float(pxy[0]), float(pxy[1])

    dyaw0 = _yaw_offset(vy0, float(state.speed))
    dyaw1 = _yaw_offset(vy1, v_new)
    yaw = float(state.yaw) + (dyaw1 - dyaw0)
    a_lat = (vy1 - vy0) / max(1e-9, dt)
    jerk = abs(a_x - float(state.a_long)) / max(1e-6, dt)
    util = friction_utilization(a_x, a_lat, mu)
    violated = []
    if util > 1.0 + 1e-6:
        violated.append("friction_circle")
    if jerk > jerk_max + 1e-3:
        violated.append("jerk_limit")
    if a_x > float(p.get("cap_brake_mps2", 8.0)) + 1e-6:
        violated.append("brake_cap")
    reaction = bool(a_x <= 1e-9 and float(act.a_long) > 1e-9
                    and (resp0 + dt) <= t_r)
    return {"state": EgoState(x=x, z=z, speed=v_new, yaw=yaw, a_long=a_x,
                             a_lat=a_lat, dims=state.dims,
                             action_id=str(getattr(act, "action_id", None)),
                             action_elapsed=t1, lateral_done=y1,
                             action_yaw=base_yaw,
                             response_elapsed=(resp0 + dt) if active else 0.0),
            "applied": {"a_long": round(a_x, 4), "a_lat": round(a_lat, 4),
                        "jerk": round(jerk, 4), "clamped_by_friction": bool(clamped),
                        "friction_utilization": round(util, 4),
                        "delay_s": float(delay_s), "dt": float(dt),
                        "dy_lateral": round(float(dy), 4),
                        "lateral_done": round(float(lat0 + dy), 4),
                        "action_elapsed": round(float(t1), 4),
                        "response_elapsed": round(float(resp0 + dt) if active else 0.0, 4),
                        "reaction_phase": reaction},
            "violations": violated,
            "model_mismatch": {"model_dt": float(p.get("model_dt", dt)),
                               "exec_dt": float(dt),
                               "note": (None if abs(float(p.get("model_dt", dt)) - float(dt)) < 1e-9
                                        else "执行步长与求解步长不同；已记录，执行仍按同一模型推进")},
            "plant_version": PLANT_VERSION}


def within_limits(state: EgoState, params: Dict[str, Any]) -> bool:
    p = dict(params or {})
    return (friction_utilization(state.a_long, state.a_lat, float(p.get("mu", 0.8))) <= 1.0 + 1e-6
            and state.a_long <= float(p.get("cap_brake_mps2", 8.0)) + 1e-6)
