# -*- coding: utf-8 -*-
"""残余风险上界（Stage 4）：R = α · P_hit(u_e*) · S̄_e。

它是什么
--------
**最佳紧急动作下的条件碰撞严重度上界**，不是 MPC 实际轨迹风险：
  * `P_hit(u_e*)` 来自动作条件求解（含未知质量 r_u）；
  * `S̄_e` 是碰撞样本的平均伤害能量（归一化到 [0,1]），
    由 `severity.py` 的 `damage_energy`（自车 Δv 口径）+ VRU/几何方向修正 α 给出；
  * 两者相乘再乘 α，得到"若只能紧急规避、最坏会到什么程度"的保守上界。

没有碰撞样本时
--------------
* `P_hit=0` → `R=0`，`status="zero_no_risk"`；
* `P_hit>0` 但没有任何碰撞样本（全部质量来自未知分支）→ `R` 不可估，
  `status="unavailable"`、`reason="no_collision_samples"`，**不填 0 也不编数**。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

RESIDUAL_VERSION = "residual-risk/1.0.0"
REF_DV_MPS = 14.0          # 参考速度变化量（≈城市碰撞中位数），用于把能量归一化到 [0,1]


def _severity_norm(dv: float, m_a: float, m_b: float, vru: bool) -> float:
    """伤害能量归一化：0.5·M_REF·Δv_sev² / (0.5·M_REF·REF²)，截到 [0,1]。"""
    try:
        import severity as S
        e = float(S.damage_energy(float(dv), float(m_a), float(m_b)))
    except Exception:  # noqa: BLE001
        m_eff = float(m_a) * float(m_b) / max(1e-6, float(m_a) + float(m_b))
        e = 0.5 * m_eff * float(dv) ** 2
    ref = 0.5 * 1500.0 * REF_DV_MPS ** 2
    s = max(0.0, min(1.0, e / ref))
    if vru:
        s = min(1.0, s * 1.4)
    return float(s)


def _alpha(geometry: str, vru: bool) -> Dict[str, Any]:
    base = {"front": 1.0, "rear": 0.7, "side": 0.9, "oncoming": 1.0}.get(
        str(geometry or "front"), 0.9)
    a = min(1.0, base * (1.15 if vru else 1.0))
    return {"value": float(a), "source": "geometry=%s,vru=%s" % (geometry, bool(vru)),
            "note": "方向/VRU 修正，与 severity.direction_weight 同源"}


def residual_risk(risk, masses=(1500.0, 1500.0), geometry: str = "front",
                  vru: bool = False, params: Optional[Dict[str, Any]] = None,
                  upper_quantile: str = "mean",
                  tail_p: Optional[float] = None) -> Dict[str, Any]:
    """`risk` 是 `ActionRisk`（best_ue）。返回可直接序列化的残余风险字典。

    `tail_p`：危险包络外（空间场）的最大单格风险，代表"包络外尾部"。
    它与 `P_hit(u_e*)` 是同一未知质量的不同投影，**取 max 而不是相加**，
    避免把同一份风险算两次；`p_used` 记录实际参与 R 的概率。
    """
    p0 = float(getattr(risk, "p_hit", 0.0))
    tail = None if tail_p is None else max(0.0, min(1.0, float(tail_p)))
    p = max(p0, tail or 0.0)
    alpha = _alpha(geometry, vru)
    dv = getattr(risk, "collision_dv_mean", None)
    n_coll = int(getattr(risk, "n_collisions", 0) or 0)
    base = {"schema_version": RESIDUAL_VERSION,
            "bound_kind": "conservative_upper_bound",
            "note": "R 是残余风险上界，不是 MPC 实际轨迹风险；两者分别存储",
            "p_hit_emergency": round(p0, 6),
            "p_used": round(p, 6),
            "tail_p": (None if tail is None else round(tail, 6)),
            "tail_applied": bool(tail is not None and tail > p0 + 1e-12),
            "alpha": alpha, "mass_kg": [float(masses[0]), float(masses[1])],
            "geometry": geometry, "vru": bool(vru),
            "n_collision_samples": n_coll,
            "action_id": getattr(getattr(risk, "action", None), "action_id", None)}
    if p <= 0.0:
        base.update({"R": 0.0, "status": "zero_no_risk",
                     "reason": "P_hit(u_e*)=0：无可达碰撞质量"})
        return base
    if dv is None or n_coll <= 0:
        base.update({"R": None, "status": "unavailable",
                     "reason": "no_collision_samples：未知质量无法给出严重度，不填 0/不编数"})
        return base
    dv_lat = getattr(risk, "collision_dv_lat_mean", None)
    dv_contact = float(dv)
    # 图口径：Δv_sev = Δv_contact − Δv_lateral（横向分量不转化为纵向伤害）
    dv_sev = max(0.0, dv_contact - abs(float(dv_lat or 0.0)))
    try:
        import severity as _S
        e_d = float(_S.collision_energy(dv_sev, float(masses[0]), float(masses[1])))
        e_ref = float(_S.collision_energy(REF_DV_MPS, 1500.0, 1500.0))
    except Exception:  # noqa: BLE001
        e_d = 0.5 * 1500.0 * dv_sev ** 2
        e_ref = 0.5 * 1500.0 * REF_DV_MPS ** 2
    s = max(0.0, min(1.0, e_d / max(1e-9, e_ref) * (1.4 if vru else 1.0)))
    r = float(alpha["value"]) * p * s
    base.update({"R": round(min(1.0, max(0.0, r)), 6),
                 "status": "ok",
                 "zero_dv_collision_samples": bool(float(dv) <= 1e-6),
                 "zero_dv_note": (None if float(dv) > 1e-6 else
                                  "碰撞样本的 Δv≈0（并排蹭碰/同速接触）：Δv 型严重度按定义为 0；"
                                  "纯几何接触的伤害未被该模型覆盖"),
                 "severity_mean": round(s, 6),
                 "delta_v_mps": round(float(dv), 4),
                 "delta_v_contact_mps": round(dv_contact, 4),
                 "delta_v_lateral_mps": (None if dv_lat is None else round(abs(float(dv_lat)), 4)),
                 "delta_v_severity_mps": round(dv_sev, 4),
                 "E_d_J": round(float(e_d), 3),
                 "E_ref_J": round(float(e_ref), 3),
                 "formula": "E_d=0.5*M_ref*dv_sev^2; dv_sev=max(0, dv_contact-|dv_lat|); "
                            "S=clip(E_d/E_ref); p=max(P_hit(u_e*), tail_p); "
                            "R=alpha*p*S",
                 "severity_note": "S 由 severity.collision_energy 归一化到 [0,1]，"
                                  "参考 Δv=%.0f m/s" % REF_DV_MPS})
    return base
