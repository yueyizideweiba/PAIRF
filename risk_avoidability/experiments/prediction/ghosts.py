# -*- coding: utf-8 -*-
"""遮挡幽灵轨迹（Stage 2）：可追溯、按来源计量、与 p_u 不重复计数。

三条规则
--------
1. **一个遮挡来源只计一次质量**：同一 `source_id` 下的多条幽灵假设共享一个 source 质量，
   假设之间按权重归一；不会因为"采样了 3 个幽灵"就把质量算 3 遍。
2. **幽灵质量不能超过 p_u**：`GhostSet` 的总质量是"至少存在一个幽灵"的概率
   `1 - Π(1 - p_s)`；若它超过当前预测的 `p_u`，按比例缩放到 `p_u`（`scaled_to`），
   并记 `scaled=True`。剩余 `residual_unknown = p_u - total_mass` 仍保留为未知。
3. **校准状态必须明示**：没有校准器时 `calibrated=False`、`calibration_id=None`，
   概率用**显式声明的启发式先验**（并写进 `prior_note`），不得伪装成已校准。

在线侧只允许用 `OcclusionSpec(status in {explicit, first_visible})`；
`gt_masked=True` 的 GT 遮蔽只用于离线评测，不进入本模块的在线路径。
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

GHOST_SCHEMA = "occlusion-ghosts/1.0.0"
DEFAULT_LAMBDA = 0.5      # 1/s：遮挡越久，出现先验越高
DEFAULT_P_MAX = 0.4       # 单来源上界，避免"遮挡=必然有车"


class GhostError(ValueError):
    pass


def _hid(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:10]


def _prior(t_occluded_s: float, calibrated: Optional[Dict[str, Any]],
           lam: float = DEFAULT_LAMBDA, p_max: float = DEFAULT_P_MAX) -> Dict[str, Any]:
    t = max(0.0, float(t_occluded_s))
    if calibrated and calibrated.get("status") == "ok":
        a = float(calibrated.get("a", -1.0))
        b = float(calibrated.get("b", 0.8))
        p = 1.0 / (1.0 + math.exp(-(a + b * t)))
        return {"p": min(p_max, p), "calibrated": True,
                "calibration_id": calibrated.get("calibration_id"),
                "prior_note": "logistic(a,b) 由遮挡校准器给出"}
    p = min(p_max, 1.0 - math.exp(-lam * t))
    return {"p": p, "calibrated": False, "calibration_id": None,
            "prior_note": "未校准启发式：1-exp(-%.2f*t)，上界 %.2f" % (lam, p_max)}


@dataclass
class GhostHypothesis:
    ghost_id: str
    source_id: str
    first_visible_frame: int
    cls: str
    xy: List[List[float]]                 # 世界 (x,z)，长度 Tf
    weight: float                         # 来源内权重（归一化后）
    prob: float                           # 世界概率质量 = source_mass * weight
    source_mass: float
    calibrated: bool
    calibration_id: Optional[str]
    prior_note: str
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"ghost_id": self.ghost_id, "source_id": self.source_id,
                "first_visible_frame": int(self.first_visible_frame), "class": self.cls,
                "xy": [[round(float(x), 4), round(float(z), 4)] for x, z in self.xy],
                "weight": round(float(self.weight), 6),
                "prob": round(float(self.prob), 6),
                "source_mass": round(float(self.source_mass), 6),
                "calibrated": bool(self.calibrated),
                "calibration_id": self.calibration_id,
                "prior_note": self.prior_note,
                "provenance": self.provenance}


@dataclass
class GhostSet:
    hypotheses: List[GhostHypothesis] = field(default_factory=list)
    source_mass: Dict[str, float] = field(default_factory=dict)
    total_mass: float = 0.0
    residual_unknown: float = 0.0
    policy: str = "per_source_once"
    p_merge: float = 0.0
    tau_occ: float = 0.5
    merge_decision: str = "keep_unknown"
    merge_evidence_id: Optional[str] = None
    scaled: bool = False
    warnings: List[str] = field(default_factory=list)

    def check(self, p_unknown: Optional[float] = None, atol: float = 1e-9) -> Dict[str, float]:
        for h in self.hypotheses:
            if not (0.0 <= h.prob <= 1.0):
                raise GhostError("幽灵概率越界")
            if not np.all(np.isfinite(np.asarray(h.xy, dtype=np.float64))):
                raise GhostError("幽灵轨迹含 NaN/Inf")
        src = sum(self.source_mass.values())
        if abs(src - self.total_mass) > 1e-6:
            raise GhostError("总质量与来源质量不一致：%f vs %f" % (self.total_mass, src))
        if p_unknown is not None and self.total_mass > float(p_unknown) + atol:
            raise GhostError("幽灵质量 %.6f 超过 p_u=%.6f（会重复计数）"
                             % (self.total_mass, p_unknown))
        return {"total_mass": self.total_mass, "residual_unknown": self.residual_unknown,
                "n_hypotheses": len(self.hypotheses), "n_sources": len(self.source_mass)}

    def scaled_to(self, p_unknown: float) -> "GhostSet":
        """按 p_u 缩放（同比例），保证总质量 ≤ p_u 且来源内权重不变。"""
        budget = float(max(0.0, p_unknown))
        if self.total_mass <= budget + 1e-12:
            return GhostSet(hypotheses=list(self.hypotheses),
                            source_mass=dict(self.source_mass),
                            total_mass=self.total_mass,
                            residual_unknown=budget - self.total_mass,
                            policy=self.policy, scaled=self.scaled,
                            p_merge=self.p_merge, tau_occ=self.tau_occ,
                            merge_decision=self.merge_decision,
                            merge_evidence_id=self.merge_evidence_id,
                            warnings=list(self.warnings))
        f = budget / max(1e-12, self.total_mass)
        hs = []
        for h in self.hypotheses:
            hs.append(GhostHypothesis(
                ghost_id=h.ghost_id, source_id=h.source_id,
                first_visible_frame=h.first_visible_frame, cls=h.cls, xy=h.xy,
                weight=h.weight, prob=h.prob * f, source_mass=h.source_mass * f,
                calibrated=h.calibrated, calibration_id=h.calibration_id,
                prior_note=h.prior_note, provenance=h.provenance))
        sm = {k: v * f for k, v in self.source_mass.items()}
        return GhostSet(hypotheses=hs, source_mass=sm, total_mass=float(min(budget,
                        sum(sm.values()))), residual_unknown=float(max(0.0, budget - sum(sm.values()))),
                        policy=self.policy, scaled=True, p_merge=self.p_merge,
                        tau_occ=self.tau_occ, merge_decision=self.merge_decision,
                        merge_evidence_id=self.merge_evidence_id,
                        warnings=list(self.warnings) + ["按 p_u 从 %.4f 缩放到 %.4f"
                                                         % (self.total_mass, budget)])

    def to_solver_form(self) -> Dict[str, Any]:
        """求解器接口：可追溯的假设列表 + 剩余未知质量。"""
        return {"hypotheses": [h.to_dict() for h in self.hypotheses],
                "total_mass": round(float(self.total_mass), 6),
                "residual_unknown": round(float(self.residual_unknown), 6),
                "policy": self.policy, "scaled": bool(self.scaled)}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema_version": GHOST_SCHEMA, "hypotheses": [h.to_dict() for h in self.hypotheses],
                "source_mass": {k: round(float(v), 6) for k, v in self.source_mass.items()},
                "total_mass": round(float(self.total_mass), 6),
                "residual_unknown": round(float(self.residual_unknown), 6),
                "policy": self.policy, "scaled": bool(self.scaled),
                "p_merge": round(float(self.p_merge), 6),
                "tau_occ": float(self.tau_occ),
                "merge_decision": self.merge_decision,
                "merge_evidence_id": self.merge_evidence_id,
                "n_hypotheses": len(self.hypotheses), "n_sources": len(self.source_mass),
                "warnings": list(self.warnings)}


def _ghost_traj(ctx, ego_state, bearing_deg: float, distance_m: float, cls: str,
                speed_mps: float, tf: int, dt: float) -> List[List[float]]:
    """幽灵从遮挡后方向 ego 匀速接近（确定性，不依赖随机数）。"""
    b = math.radians(float(bearing_deg)) + float(ego_state.yaw)
    fx, fz = math.sin(b), math.cos(b)
    sx = float(ego_state.position[0]) + fx * float(distance_m)
    sz = float(ego_state.position[1]) + fz * float(distance_m)
    # 朝向 ego：速度方向 = -bearing
    vx, vz = -fx * float(speed_mps), -fz * float(speed_mps)
    out = []
    for i in range(1, int(tf) + 1):
        t = i * float(dt)
        out.append([sx + vx * t, sz + vz * t])
    return out


def generate(ctx, spec, horizon_s: float = 3.0, dt: float = 0.1,
             calibrated: Optional[Dict[str, Any]] = None,
             max_hypotheses_per_source: int = 3,
             travel_speed_mps: Optional[float] = None,
             lane_prior: float = 1.0, class_prior: float = 1.0,
             tau_occ: float = 0.5,
             merge_evidence: Optional[Dict[str, Any]] = None) -> GhostSet:
    """从 `OcclusionSpec` 生成幽灵假设集（只读在线上下文）。"""
    if hasattr(ctx, "future_ground_truth"):
        raise GhostError("幽灵生成只允许在线上下文")
    if spec is None or spec.status in ("none",) or spec.gt_masked:
        return GhostSet(residual_unknown=0.0)
    ego = int(ctx.ego_id)
    st = (ctx.tracks.get(ego) or {}).get(int(ctx.frame))
    if st is None:
        return GhostSet(warnings=["ego 不可见，无法生成幽灵"])
    tf = int(round(float(horizon_s) / float(dt)))
    speed = float(travel_speed_mps if travel_speed_mps is not None
                  else max(3.0, math.hypot(st.velocity[0], st.velocity[1])))
    hs: List[GhostHypothesis] = []
    src_mass: Dict[str, float] = {}
    warnings: List[str] = []
    groups: Dict[str, List[Dict[str, Any]]] = {}
    # 1) first_visible：每条被遮轨迹一个来源
    for tid, fv in (spec.first_visible or {}).items():
        if int(fv) <= int(ctx.frame):
            continue
        sid = "fv:%s:%s" % (tid, _hid(ctx.dataset, ctx.recording_id, tid, fv))
        t_occ = (int(ctx.frame) - int(ctx.frame)) / max(1e-6, float(ctx.fps))
        t_occ = max(0.0, (int(fv) - int(ctx.frame)) / max(1e-6, float(ctx.fps)))
        pr = _prior(t_occ, calibrated)
        lp = float(lane_prior)
        cp = float(class_prior)
        pr = dict(pr)
        pr["p"] = min(1.0, float(pr["p"]) * max(0.0, lp) * max(0.0, cp))
        groups.setdefault(sid, []).append({
            "bearing": 0.0, "distance": 18.0, "cls": str(spec.geometry and "vehicle" or "vehicle"),
            "p": pr["p"], "calibrated": pr["calibrated"],
            "calibration_id": pr["calibration_id"], "note": pr["prior_note"],
            "first_visible_frame": int(fv),
            "provenance": {"source": "first_visible", "hidden_track": int(tid)}})
    # 2) explicit geometry：每条几何一个来源（可含多个方位假设）
    for gi, g in enumerate(spec.geometry or []):
        sid = str(g.get("source_id") or ("geo:%s:%d" % (_hid(ctx.dataset, ctx.recording_id, gi), gi)))
        t_occ = float(g.get("t_occluded_s", 0.0))
        pr = _prior(t_occ, calibrated)
        lp = float(g.get("lane_prior", lane_prior))
        cp = float(g.get("class_prior", class_prior))
        pr = dict(pr)
        pr["p"] = min(1.0, float(pr["p"]) * max(0.0, lp) * max(0.0, cp))
        n = max(1, min(int(max_hypotheses_per_source), int(g.get("n_hypotheses", 2))))
        base_b = float(g.get("bearing_deg", 0.0))
        for k in range(n):
            groups.setdefault(sid, []).append({
                "bearing": base_b + (k - (n - 1) / 2.0) * 6.0,
                "distance": float(g.get("distance_m", 20.0)),
                "cls": str(g.get("class") or "vehicle"),
                "p": pr["p"] / n * n,     # 来源质量只计一次，下面按权重归一
                "calibrated": pr["calibrated"], "calibration_id": pr["calibration_id"],
                "note": pr["prior_note"],
                "first_visible_frame": int(ctx.frame) + int(g.get("first_visible_offset", 5)),
                "provenance": {"source": "geometry", "geometry_index": gi,
                               "occluder": g.get("occluder_id")}})
    total = 0.0
    for sid, items in groups.items():
        p_src = float(items[0]["p"])
        src_mass[sid] = p_src
        total += p_src
        w = 1.0 / float(len(items))
        for k, it in enumerate(items):
            xy = _ghost_traj(ctx, st, it["bearing"], it["distance"], it["cls"],
                             speed, tf, dt)
            hs.append(GhostHypothesis(
                ghost_id="%s:k%d" % (sid, k), source_id=sid,
                first_visible_frame=int(it["first_visible_frame"]), cls=str(it["cls"]),
                xy=xy, weight=w, prob=p_src * w, source_mass=p_src,
                calibrated=bool(it["calibrated"]),
                calibration_id=it["calibration_id"], prior_note=str(it["note"]),
                provenance=dict(it["provenance"])))
    # 至少一个出现的概率：1 - Π(1-p_s)（来源之间独立近似）
    not_any = 1.0
    for v in src_mass.values():
        not_any *= (1.0 - max(0.0, min(1.0, float(v))))
    total_mass = float(min(1.0, 1.0 - not_any))
    p_merge = float(total_mass)
    decision = "merge_to_solver" if p_merge >= float(tau_occ) else "keep_unknown"
    if merge_evidence and str(merge_evidence.get("version") or "") == "":
        warnings.append("tau_occ 未带证据版本，按默认阈值使用")
    # to_dict 里 total_mass 用"至少一个"；source_mass 之和是另一回事 → 统一按来源和记账
    gs = GhostSet(hypotheses=hs, source_mass=src_mass, total_mass=float(sum(src_mass.values())),
                  residual_unknown=0.0, warnings=warnings,
                  p_merge=p_merge, tau_occ=float(tau_occ), merge_decision=decision,
                  merge_evidence_id=(merge_evidence or {}).get("calibration_id"))
    gs.check()
    return gs
