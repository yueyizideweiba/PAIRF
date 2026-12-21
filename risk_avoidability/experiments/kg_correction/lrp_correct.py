# -*- coding: utf-8 -*-
"""LRP 后验校正（Stage 5）：用已验证历史误差校正 lrp_forecast，但不篡改 gt_lrp。

保留三种结果：
  * `raw`：lrp_forecast 原输出；
  * `corrected`：按历史误差中位偏移/尺度校正后的 p10/p50/p90；
  * `executable`：默认执行帧（p10，来自 corrected；证据不足时回退 raw 并标 status）。

`p50/p90` 只作后验展示，不进入默认执行触发。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

LRP_CORRECTION_VERSION = "lrp-correction/1.0.0"


def _median(v: Sequence[float]) -> float:
    s = sorted(float(x) for x in v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def correct(raw: Optional[Dict[str, Any]], errors: Sequence[Dict[str, float]],
            now_frame: int, min_evidence: int = 3) -> Dict[str, Any]:
    """errors: [{"predicted": frame, "actual": frame}]，只来自已兑现的历史帧。"""
    raw = dict(raw or {})
    raw_view = {"p10": raw.get("t_lrp_p10"), "p50": raw.get("t_lrp_p50"),
                "p90": raw.get("t_lrp_p90"), "status": raw.get("status", "unavailable"),
                "confidence": raw.get("confidence"), "abstain": bool(raw.get("abstain"))}
    out = {"schema_version": LRP_CORRECTION_VERSION, "raw": raw_view,
           "corrected": None, "executable": None,
           "gt_note": "gt_lrp 是离线标签，本函数不修改、也不从校正结果反推",
           "now_frame": int(now_frame)}
    if raw_view["status"] != "ok" or raw_view["abstain"] or raw_view["p50"] is None:
        out.update({"status": "abstain", "reason": "raw_forecast_abstain_or_unavailable",
                    "evidence_n": 0})
        if raw_view["p10"] is not None:
            out["executable"] = {"frame": float(raw_view["p10"]), "quantile": "p10",
                                 "source": "raw_fallback", "status": "fallback"}
        return out
    if len(errors) < int(min_evidence):
        out.update({"status": "abstain",
                    "reason": "insufficient_history：%d < %d" % (len(errors), min_evidence),
                    "evidence_n": len(errors),
                    "executable": {"frame": float(raw_view["p10"]), "quantile": "p10",
                                   "source": "raw_fallback", "status": "fallback"}})
        return out
    shifts = [float(e["actual"]) - float(e["predicted"]) for e in errors]
    shift = _median(shifts)
    spread = _median([abs(s - shift) for s in shifts])
    p10 = float(raw_view["p10"] or raw_view["p50"]) + shift - 0.5 * spread
    p50 = float(raw_view["p50"]) + shift
    p90 = float(raw_view["p90"] or raw_view["p50"]) + shift + 0.5 * spread
    p10 = max(float(now_frame), p10)
    p50 = max(p10, p50)
    p90 = max(p50, p90)
    out.update({"status": "ok",
                "corrected": {"p10": round(p10, 3), "p50": round(p50, 3),
                              "p90": round(p90, 3), "shift_frames": round(shift, 3),
                              "spread_frames": round(spread, 3)},
                "confidence": round(min(1.0, max(0.0,
                                                 float(raw_view.get("confidence") or 0.5)
                                                 * min(1.0, len(errors) / 6.0))), 4),
                "evidence_n": len(errors),
                "executable": {"frame": round(p10, 3), "quantile": "p10",
                               "source": "lrp_forecast_corrected", "status": "ok"},
                "note": "执行只用 p10；p50/p90 仅后验展示"})
    return out


def check_order(view: Dict[str, Any]) -> bool:
    c = view.get("corrected")
    if not c:
        return True
    return float(c["p10"]) <= float(c["p50"]) <= float(c["p90"])

