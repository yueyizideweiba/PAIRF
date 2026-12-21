# -*- coding: utf-8 -*-
"""候选动作集（Stage 3）：覆盖保持 / 纯制动 / 左右纯转向 / 联合动作。

构造规则
--------
* `u0`：无干预（不制动、不转向），单独定义，不算在 U_c/U_e 里；
* 纯制动：`a_long ∈ {0.5, 0.75, 1.0}×cap_brake`（U_e）与 `≤ a_comfort`（U_c）；
* 纯转向：所需净空 `W_clr = (w_a+w_b)/2 + δ` 的 {0.6, 1.0, 1.4} 倍，左右各一组；
* 联合：制动（0.5/0.75 cap）与转向组合，按摩擦圆 `(a_x/μg)²+(a_y/μg)²≤1` 过滤；
* **U_c ⊆ U_e 由构造保证**：U_c 里每个动作都会补进 U_e（参数完全一致）。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .primitives import friction_lat_cap
from .types import Action, ActionSet, TrajectoryHypothesis

ACTION_VERSION = "action-set/1.0.0"


def required_clearance(dims_a: Sequence[float], dims_b: Sequence[float],
                       margin_m: float = 0.2) -> float:
    """横向净空：两车半宽之和 + 余量（OBB 感知，不是一个车道宽）。"""
    return 0.5 * float(dims_a[0]) + 0.5 * float(dims_b[0]) + float(margin_m)


def _lat_accel_for(y: float, duration: float) -> float:
    """smoothstep 位移剖面的峰值横向加速度上界：6y/T²。"""
    return 6.0 * abs(float(y)) / max(1e-3, float(duration) ** 2)


def time_available(ego_state, hypotheses: Sequence[TrajectoryHypothesis],
                   default_s: float = 2.0) -> float:
    """到最近假设的"可用时间"：沿当前速度方向到第一帧假设点的距离 / 闭合速度。"""
    vx, vz = float(ego_state.velocity[0]), float(ego_state.velocity[1])
    sp = math.hypot(vx, vz)
    if sp < 1e-6:
        return float(default_s)
    fx, fz = vx / sp, vz / sp
    best = float(default_s)
    for h in hypotheses:
        if not h.xy:
            continue
        dx = float(h.xy[0][0]) - float(ego_state.position[0])
        dz = float(h.xy[0][1]) - float(ego_state.position[1])
        s = dx * fx + dz * fz
        if s > 0:
            best = min(best, s / sp)
    return max(1e-3, best)


def build_actionset(ego_state, hypotheses: Sequence[TrajectoryHypothesis],
                    params: Dict[str, Any], horizon_s: float, dt: float,
                    steer_mults: Sequence[float] = (0.6, 1.0),
                    duration: Optional[float] = None) -> ActionSet:
    p = dict(params or {})
    t_r = float(p.get("t_react", p.get("t_reaction_s", 0.7)))
    jerk = float(p.get("jerk_mps3", 20.0))
    cap_brake = float(p.get("cap_brake_mps2", 7.75))
    a_comf = float(p.get("a_comfort_mps2", 3.0))
    a_lat_comf = float(p.get("a_lat_comfort_mps2", 3.0))
    cap_lat = float(p.get("cap_lat_mps2", 7.75))
    margin = float(p.get("lateral_clearance_margin_m", 0.2))
    eg = list(ego_state.dimensions)
    clears = [required_clearance(eg, h.dimensions, margin) for h in hypotheses] or [2.2]
    w_clr = max(clears)
    if duration is None:
        # 横向动作必须在**接触之前**完成：可用时间 = 到最近假设的时间 − 反应时间
        t_avail = time_available(ego_state, hypotheses)
        duration = max(0.3, min(1.2, t_avail - t_r))
    duration = float(duration)
    notes: List[str] = ["横向动作时长 %.2f s（按最早接触时间反推）" % duration,
                        "图口径横向下界 a_lat^cand=2W/T²（T=W/v）已随动作记录；"
                        "实际可完成性由 rollout+首接触判定"]
    u0 = Action("u0", "keep", 0.0, 0.0, t_react=t_r, jerk=jerk, set_name="u0",
                steer_penalty=0.0)
    ue: List[Action] = []
    uc: List[Action] = []

    def _reachable(y_req: float, a_cap: float, T: float) -> float:
        """在 T 秒内、峰值横向加速度 ≤ a_cap 时能实际完成的横移（否则按可完成量截断）。"""
        return float(min(abs(float(y_req)), 0.25 * max(0.0, float(a_cap)) * T * T))

    speed_now = max(0.1, float(math.hypot(*ego_state.velocity)))

    def _lat_gate(y: float) -> Tuple[float, bool]:
        """图口径的横向可行性：T=W_clr/v，a_lat^cand=2W/T²（作为保守下界记录）。"""
        t_clr = max(1e-3, abs(float(y)) / speed_now)
        a_cand = 2.0 * abs(float(y)) / (t_clr * t_clr)
        return float(a_cand), bool(a_cand <= cap_lat + 1e-9)

    def _add(dst: List[Action], kind: str, a_long: float, y_lat: float, tag: str) -> None:
        a_cand, feas = (None, None) if abs(y_lat) < 1e-9 else _lat_gate(y_lat)
        dst.append(Action("%s-%s-a%.2f-y%.2f" % (tag, kind, a_long, y_lat), kind,
                          a_long=float(a_long), y_lat=float(y_lat), t_react=t_r,
                          jerk=jerk, duration=duration,
                          set_name=("uc" if dst is uc else "ue"),
                          steer_penalty=(0.0 if abs(y_lat) < 1e-9 else 0.25),
                          lateral_required_accel=a_cand,
                          lateral_feasible_by_clearance=feas))

    # ---- U_e：紧急能力内的完整动作集
    for frac in (0.5, 0.75, 1.0):
        _add(ue, "brake", cap_brake * frac, 0.0, "ue")
    for m in steer_mults:
        y = _reachable(w_clr * float(m), cap_lat, duration)
        if y < 0.3:
            continue
        for sgn, kind in ((1.0, "steer_left"), (-1.0, "steer_right")):
            _add(ue, kind, 0.0, sgn * y, "ue")
    for frac in (0.5, 0.75):
        a_x = cap_brake * frac
        lat_room = friction_lat_cap(a_x, p)
        for m in steer_mults:
            y = _reachable(w_clr * float(m), lat_room, duration)
            if y < 0.3:
                continue
            for sgn, kind in ((1.0, "steer_left"), (-1.0, "steer_right")):
                _add(ue, "combo", a_x, sgn * y, "ue")
        if not any(abs(x.a_long - a_x) < 1e-9 and abs(x.y_lat) > 1e-9 for x in ue):
            notes.append("制动 %.2f 时摩擦圆无剩余横向能力，联合动作被过滤" % a_x)
    # ---- U_c：舒适能力内（含舒适加速作为"保持/提速"选项）
    for frac in (0.5, 1.0):
        _add(uc, "brake", min(a_comf, cap_brake) * frac, 0.0, "uc")
    for m in steer_mults:
        y = _reachable(w_clr * float(m), a_lat_comf, duration)
        if y < 0.3:
            continue
        for sgn, kind in ((1.0, "steer_left"), (-1.0, "steer_right")):
            _add(uc, kind, 0.0, sgn * y, "uc")
    for frac in (0.5,):
        a_x = min(a_comf, cap_brake) * frac
        lat_room = friction_lat_cap(a_x, p)
        for m in steer_mults:
            y = _reachable(w_clr * float(m), min(a_lat_comf, lat_room), duration)
            if y < 0.3:
                continue
            for sgn, kind in ((1.0, "steer_left"), (-1.0, "steer_right")):
                _add(uc, "combo", a_x, sgn * y, "uc")
    # 舒适加速（保持/提速档）：默认力度小，避免把"加速"当规避
    if bool(p.get("allow_comfort_accel", False)):
        _add(uc, "accel", -min(1.0, a_comf * 0.3), 0.0, "uc")
    # ---- U_c ⊆ U_e：把 U_c 未覆盖的动作补进 U_e（参数完全一致）
    for a in uc:
        if not any(abs(a.a_long - b.a_long) < 1e-9 and abs(a.y_lat - b.y_lat) < 1e-9
                   for b in ue):
            ue.append(Action(a.action_id.replace("uc", "ue"), a.kind, a.a_long, a.y_lat,
                             t_react=a.t_react, jerk=a.jerk, duration=a.duration,
                             set_name="ue", steer_penalty=a.steer_penalty))
    return ActionSet(uc=uc, ue=ue, u0=u0, notes=notes)


def action_cost(action: Action, params: Dict[str, Any]) -> float:
    """代价：努力比 + 转向惩罚 + 超过舒适制动的额外惩罚。"""
    p = dict(params or {})
    cap = max(1e-6, float(p.get("cap_brake_mps2", 7.75)))
    a_comf = float(p.get("a_comfort_mps2", 3.0))
    cost = float(action.a_long) / cap
    cost += float(action.steer_penalty) * (abs(float(action.y_lat)) / 2.0)
    cost += 0.5 * max(0.0, float(action.a_long) - a_comf) / cap
    return float(cost)
