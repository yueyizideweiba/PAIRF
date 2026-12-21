# -*- coding: utf-8 -*-
"""模态概率校正器（Stage 5）：用**已兑现**的历史误差校正后验与不确定性。

不做在线 GNN 反向传播；只做可追溯的贝叶斯/经验校正：
  * 每个模态的历史命中率 `h_k = (hits_k+a)/(n_k+a+b)`（Beta 先验）；
  * 权重 `w_k ∝ w_k^prior · (h_k / w_k^prior)^γ`，再按 `1−p_u` 归一；
  * `p_u` 按误差趋势缩放（不确定性增大 → 未知质量增大）；
  * 证据不足 → `abstain`，原样返回；
  * 校正前后都检查 `Σp_k + p_u = 1`。
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence

CORRECTOR_VERSION = "kg-mode-corrector/1.0.0"

DEFAULT_CONFIG = {"gamma": 1.0, "beta_a": 1.0, "beta_b": 1.0,
                  "min_evidence": 20, "min_per_mode": 5,
                  "pu_min": 0.0, "pu_max": 0.95,
                  "resid_gain": 1.0, "resid_clip": [-0.15, 0.35],
                  "uncertainty_n_ref": 40}


def _checksum(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()[:16]


def calibrator_id(config: Dict[str, Any], stats: Dict[str, Any]) -> str:
    return "kgcorr-" + _checksum({"config": config, "stats": stats})


def _empty(stats, config, reason: str, probs, p_u):
    return {"status": "abstain", "reason": reason,
            "p_before": [float(x) for x in probs], "p_u_before": float(p_u),
            "p_after": [float(x) for x in probs], "p_u_after": float(p_u),
            "delta_max": 0.0, "evidence_n": int((stats or {}).get("n") or 0),
            "calibrator_version": calibrator_id(config, stats or {}),
            "confidence": 0.0, "checks": {"mass_before": round(float(sum(probs) + p_u), 9),
                                          "mass_after": round(float(sum(probs) + p_u), 9)}}


def correct_probs(probs: Sequence[float], p_u: float,
                  stats: Optional[Dict[str, Any]],
                  config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config or {})
    p = [max(0.0, float(x)) for x in probs]
    pu = max(0.0, min(1.0, float(p_u)))
    s = stats or {}
    n = int(s.get("n") or 0)
    hits = [int(x) for x in (s.get("mode_hits") or [])]
    ns = [int(x) for x in (s.get("mode_n") or [])]
    if not p:
        return _empty(s, cfg, "no_modes", p, pu)
    if n < int(cfg["min_evidence"]):
        return _empty(s, cfg, "insufficient_evidence：n=%d < %d" % (n, cfg["min_evidence"]), p, pu)
    if len(hits) != len(p) or len(ns) != len(p):
        return _empty(s, cfg, "stats_shape_mismatch", p, pu)
    if min(ns) < int(cfg["min_per_mode"]):
        return _empty(s, cfg, "per_mode_evidence_insufficient", p, pu)
    p_known = max(1e-9, sum(p))
    w = [x / p_known for x in p]
    a, b = float(cfg["beta_a"]), float(cfg["beta_b"])
    gamma = float(cfg["gamma"])
    score, ratios = [], []
    for k in range(len(p)):
        h = (hits[k] + a) / (ns[k] + a + b)
        prior = max(1e-6, w[k])
        r = (h / prior) ** gamma
        ratios.append(r)
        score.append(w[k] * r)
    z = sum(score)
    if not math.isfinite(z) or z <= 0:
        return _empty(s, cfg, "degenerate_scores", p, pu)
    w_new = [x / z for x in score]
    # 不确定性：误差趋势相对参考值 → p_u 缩放
    resid = s.get("resid")
    ref = float(s.get("resid_ref") or 1.0)
    factor = 1.0
    if resid is not None:
        raw = (float(resid) - ref) / max(1e-9, ref) * float(cfg["resid_gain"])
        lo, hi = cfg["resid_clip"]
        factor = 1.0 + max(float(lo), min(float(hi), raw))
    pu_new = max(float(cfg["pu_min"]), min(float(cfg["pu_max"]), pu * factor))
    p_new = [(1.0 - pu_new) * x for x in w_new]
    # 数值清理：保证质量和为 1
    ssum = sum(p_new) + pu_new
    if ssum <= 0:
        return _empty(s, cfg, "zero_mass", p, pu)
    p_new = [x / ssum for x in p_new]
    pu_new = pu_new / ssum
    conf = min(1.0, n / float(cfg["uncertainty_n_ref"])) * (
        1.0 / (1.0 + 2.0 * float(resid if resid is not None else 1.0)))
    return {"status": "ok", "reason": None,
            "p_before": [float(x) for x in p], "p_u_before": float(pu),
            "p_after": [float(x) for x in p_new], "p_u_after": float(pu_new),
            "delta_max": float(max([abs(x - y) for x, y in zip(p_new, p)] + [0.0])),
            "p_u_delta": float(pu_new - pu),
            "likelihood_ratios": [round(float(x), 6) for x in ratios],
            "evidence_n": n,
            "evidence_source": s.get("source"),
            "evidence_split": s.get("split"),
            "offline": bool(s.get("offline", False)),
            "calibrator_version": calibrator_id(cfg, s),
            "confidence": round(float(conf), 4),
            "checks": {"mass_before": round(float(sum(p) + pu), 9),
                       "mass_after": round(float(sum(p_new) + pu_new), 9)},
            "note": "只校正后验/不确定性；相态仍由重新求解得到"}


def save(path: str, payload: Dict[str, Any]) -> None:
    import json as _j
    with open(path, "w", encoding="utf-8") as fh:
        _j.dump(payload, fh, ensure_ascii=False, indent=2, allow_nan=False)


def load(path: str) -> Dict[str, Any]:
    import json as _j
    with open(path, encoding="utf-8") as fh:
        return _j.load(fh)
