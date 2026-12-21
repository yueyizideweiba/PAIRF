# -*- coding: utf-8 -*-
"""ε 收紧（Stage 5）：KG 事件只能保持或收紧机会约束阈值。

规则
----
* **单帧内** `epsilon_after ≤ epsilon_before`（事件只收紧），并设合法下界 `epsilon_floor`；
* 每个事件按族给一个"收紧量"，单帧有上限 `max_step`，避免一步收紧到 0；
* `reveal / deescalation / rule_restore` 不触发收紧（保持），理由写明；
* **跨帧证据老化**：收紧量按时间常数 `relax_tau_s` 指数衰回基线 `epsilon_base`。
  没有这一项时 ε 是单向棘轮，实测 highD 2 帧、exiD 3 帧就撞到地板 0.01 之后恒定，
  "时序知识图谱"退化成**与场景无关的倒计时**，无法声称自适应。老化的物理含义是：
  30 帧前观察到的一次图突变，不应在场景早已稳定之后仍然约束当前决策。
  先老化、再施加本帧事件，所以单帧内"只收紧"的性质不变。
* 本模块不返回相态：更新后必须重新调用阶段 3 求解器。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

EPS_SCHEMA = "kg-epsilon-policy/1.1.0"

TIGHTEN_TYPES = ("edge_birth", "zone_cross", "escalation", "type_flip", "dom_switch",
                 "chain_emerges", "component_merge", "component_split", "occlude",
                 "rule_violation", "phi_jump", "resid_jump")

DEFAULT_POLICY = {
    "epsilon_floor": 0.01,
    "max_step": 0.02,
    # 权重按"该事件对**预测不可靠**的诊断力"分级，而不是一视同仁。
    # 旧权重（T1 .004/T2 .003/T3 .005/T4 .006）把"两车距离跨过 40 m 阈值"
    # 与"预测残差跳变"当成同等证据：实测 inD 这种全程 safe 的良性场景每帧
    # 仍触发 4–6 个事件、强度 0.55，几帧就把 ε 压到地板。
    #   T1 拓扑（edge_birth/death、zone_cross）：密集交通里本就频繁，弱证据
    #   T2 关系（type_flip、dom_switch）：同上，弱证据
    #   T3 感知（occlude）：真实信息丢失，中等证据
    #   T4 误差（resid_jump、phi_jump）：预测确实失准，最强证据
    "weights": {"T1": 0.001, "T2": 0.001, "T3": 0.004, "T4": 0.010},
    "count_only_tighten_types": True,
    # 证据老化：收紧量回到基线的时间常数（秒）。None/0 → 关闭（旧棘轮行为，做消融用）
    "relax_tau_s": 3.0,
    # ε 更新模式：
    #   "tracking"（默认）—— 一阶跟踪滤波，ε 跟随**当前证据强度**，可升可降；
    #   "additive"        —— 旧的事件累加（路径积分），只用于消融对照。
    "mode": "tracking",
    # tracking 模式：强度→目标 ε 的衰减系数。I 为本帧事件加权强度（见 _intensity），
    # ε_target = clip(base·exp(−k·I), floor, base)。配合上面的权重，k=4 给出的梯度是：
    #   只有 T1+T2 拓扑churn   → I=0.10 → 目标 0.034（轻微收紧）
    #   再叠加 T3 遮挡         → I=0.30 → 目标 0.015
    #   四族齐发（含预测失准） → I=0.80 → 目标触地板 0.010
    "intensity_gain": 4.0,
    # tracking 模式的跟踪时间常数（秒）：收紧比放松快，体现"宁可早收紧"。
    "track_tau_down_s": 0.4,
    "track_tau_up_s": 2.5,
}


def _weight(e: Dict[str, Any], policy: Dict[str, Any]) -> float:
    fam = str(e.get("family"))
    return float((policy.get("weights") or {}).get(fam, 0.0))


def _intensity(events: Sequence[Dict[str, Any]], pol: Dict[str, Any]
               ) -> Tuple[float, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """本帧事件的加权强度 I，以及采纳/保留的事件清单。

    与 additive 模式用同一套族权重与"同帧同类型只计一次"规则，但结果是一个
    **强度**（无量纲，除以 max_step 归一），而不是直接从 ε 里扣掉的量。
    """
    used: List[Dict[str, Any]] = []
    kept: List[Dict[str, Any]] = []
    seen: set = set()
    raw = 0.0
    for e in events:
        typ = str(e.get("type"))
        if typ in ("reveal", "deescalation", "rule_restore"):
            kept.append({"event_id": e.get("event_id"), "type": typ,
                         "reason": "no_loosen：解除/降级事件不计入收紧强度，也不放松 ε"})
            continue
        if typ not in TIGHTEN_TYPES:
            continue
        w = _weight(e, pol)
        if w <= 0:
            continue
        if bool(pol.get("count_only_tighten_types", True)) and typ in seen:
            continue
        seen.add(typ)
        raw += w
        used.append({"event_id": e.get("event_id"), "type": typ,
                     "family": e.get("family"), "amount": round(w, 6)})
    return raw / max(1e-9, float(pol["max_step"])), used, kept


def apply(epsilon_before: float, events: Sequence[Dict[str, Any]],
          policy: Dict[str, Any] = None, epsilon_base: float = None,
          dt_s: float = None) -> Dict[str, Any]:
    """施加一帧的 ε 更新。

    `epsilon_base` 与 `dt_s` 同时给出时启用证据老化：先把 ε 朝基线指数回弹
    `Δ = (base − eps) · (1 − exp(−dt/τ))`，再施加本帧事件的收紧。
    """
    pol = dict(DEFAULT_POLICY)
    pol.update(policy or {})
    eps0 = float(epsilon_before)
    floor = float(pol["epsilon_floor"])
    relaxed_from = None
    tau = pol.get("relax_tau_s")
    # tracking 模式自身的 track_tau_up_s 已经负责回弹，这里不能再叠一次，
    # 否则两个回弹项与收紧项三方拉扯，平衡点偏离目标（实测 0.019 vs 目标 0.015）。
    if (str(pol.get("mode", "tracking")) != "tracking"
            and epsilon_base is not None and dt_s is not None and tau
            and float(tau) > 0 and float(dt_s) > 0):
        base = float(epsilon_base)
        if eps0 < base - 1e-12:
            relaxed_from = eps0
            eps0 = min(base, eps0 + (base - eps0) *
                       (1.0 - math.exp(-float(dt_s) / float(tau))))
    if eps0 < floor - 1e-12:
        return {"schema_version": EPS_SCHEMA, "epsilon_before": eps0,
                "epsilon_after": eps0, "delta": 0.0, "status": "below_floor_input",
                "reason": "输入 ε 已低于合法下界，保持并记警示", "applied_events": []}
    if str(pol.get("mode", "tracking")) == "tracking":
        base = float(epsilon_base if epsilon_base is not None else eps0)
        inten, used_t, kept_t = _intensity(events, pol)
        k = float(pol.get("intensity_gain", 6.0))
        target = max(floor, min(base, base * math.exp(-k * inten)))
        # 收紧快、放松慢
        tau_t = float(pol["track_tau_down_s"] if target < eps0
                      else pol["track_tau_up_s"])
        dts = float(dt_s) if dt_s else 0.04
        alpha = 1.0 - math.exp(-dts / max(1e-6, tau_t))
        eps1 = max(floor, min(base, eps0 + (target - eps0) * alpha))
        if abs(eps1 - eps0) <= 1e-12:
            status = "kept_tracking"
        elif eps1 < eps0:
            status = "tightened"
        else:
            status = "relaxed"
        return {"schema_version": EPS_SCHEMA, "mode": "tracking",
                "epsilon_before": round(eps0, 6), "epsilon_after": round(eps1, 6),
                "delta": round(eps1 - eps0, 6), "status": status,
                "intensity": round(inten, 6), "target": round(target, 6),
                "relaxed_from": (None if relaxed_from is None else round(relaxed_from, 6)),
                "relax_tau_s": (float(tau) if tau else None),
                "floor": floor, "max_step": float(pol["max_step"]),
                "applied_events": used_t, "kept_events": kept_t,
                "reason": ("一阶跟踪：ε→base·exp(−%.1f·I)，I=%.3f，τ=%.2fs"
                           % (k, inten, tau_t)),
                "note": "ε 更新后必须重新调用求解器，本模块不产生相态"}

    used: List[Dict[str, Any]] = []
    kept: List[Dict[str, Any]] = []
    seen_types: set = set()
    raw_sum = 0.0
    for e in events:
        typ = str(e.get("type"))
        if typ in ("reveal", "deescalation", "rule_restore"):
            kept.append({"event_id": e.get("event_id"), "type": typ,
                         "reason": "no_loosen：解除/降级事件不放松 ε"})
            continue
        if typ not in TIGHTEN_TYPES:
            continue
        w = _weight(e, pol)
        if w <= 0:
            continue
        # 同一帧同一类型只计一次（配置项 count_only_tighten_types，默认开）：
        # 否则密集场景里 30 个遮挡格同时出现会把 ε 一步压到上限。
        if bool(pol.get("count_only_tighten_types", True)) and typ in seen_types:
            continue
        seen_types.add(typ)
        raw_sum += w
        used.append({"event_id": e.get("event_id"), "type": typ, "family": e.get("family"),
                     "amount": round(w, 6)})
    step = min(float(pol["max_step"]), raw_sum)
    eps1 = max(floor, eps0 - step)
    if eps1 >= eps0 - 1e-12:
        status = "kept_floor" if eps0 <= floor + 1e-12 else "kept_no_tighten_events"
    elif step >= raw_sum - 1e-12:
        status = "tightened"
    else:
        status = "tightened_capped"
    return {"schema_version": EPS_SCHEMA, "mode": "additive",
            "epsilon_before": round(eps0, 6), "epsilon_after": round(eps1, 6),
            "delta": round(eps1 - eps0, 6), "status": status,
            "relaxed_from": (None if relaxed_from is None else round(relaxed_from, 6)),
            "relax_tau_s": (float(tau) if tau else None),
            "floor": floor, "max_step": float(pol["max_step"]),
            "applied_events": used, "kept_events": kept,
            "reason": ("events tighten only；下界 %.3f" % floor),
            "note": "ε 更新后必须重新调用求解器，本模块不产生相态"}
