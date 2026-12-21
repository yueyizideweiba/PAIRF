# -*- coding: utf-8 -*-
"""时间输出（Stage 4）：连续帧的 p_hit0(t)/A_c(t)/A_e(t)/相态 + WCS/TAI + criterion_lrp。

约定
----
* 序列按 frame 升序，保留原始值（不截断、不平滑）；
* `WCS = -ΔA_c/Δt`，取 warning 帧 → occurrence 帧区间；A_c 下降 ⇒ WCS>0；
* `TAI = Δt_{warn→occ} / t_r`；没有有效窗口、已先 impact、时间不足 → **null + reason**；
* `criterion_lrp` = 紧急可避（A_e ≥ 1−ε）的**最后一帧**；无事件（右删失）或先撞击时
  不给假 LRP，只给状态与原因。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

TEMPORAL_VERSION = "temporal-avoidability/1.0.0"


def _reason(code: str) -> str:
    return {"no_warning_window": "没有进入 warning/danger 的帧，无法定义 Δt_warn→occ",
            "no_occurrence": "没有进入 occurrence 的帧（无事件/右删失），不构造 LRP",
            "impact_first": "先发生实际接触（impact），LRP 不适用",
            "insufficient_time": "warning→occurrence 跨度不足一个 Δt",
            "t_r_invalid": "反应时间 t_r ≤ 0，TAI 无定义",
            "censored": "窗口结束时仍未进入 occurrence（右删失）",
            "no_frame_emergency_avoidable": "没有任何一帧满足 A_e ≥ 1−ε"}.get(code, code)


def evaluate_sequence(results: Sequence[Tuple[int, Any]], fps: float, t_react: float,
                      epsilon: float, impact_frame: Optional[int] = None
                      ) -> Dict[str, Any]:
    """`results` = [(frame, AvoidabilityResult), ...]。"""
    fps = float(fps)
    rows: List[Dict[str, Any]] = []
    for f, r in sorted(results, key=lambda x: int(x[0])):
        rows.append({"frame": int(f), "t": round(int(f) / fps, 4),
                     "p_hit0": round(float(r.p_hit0), 6),
                     "a_c": round(float(r.a_c), 6), "a_e": round(float(r.a_e), 6),
                     "phase": r.phase, "aeb": bool(r.aeb),
                     "quality_flags": list(r.quality_flags or [])[:5]})
    if not rows:
        return {"schema_version": TEMPORAL_VERSION, "status": "unavailable",
                "reason": "empty_series", "series": []}
    idx = {r["frame"]: i for i, r in enumerate(rows)}
    first = {k: next((r["frame"] for r in rows if r["phase"] == k), None)
             for k in ("warning", "danger", "occurrence", "impact")}
    impact = int(impact_frame) if impact_frame is not None else first["impact"]
    warn = first["warning"] if first["warning"] is not None else first["danger"]
    occ = first["occurrence"]
    reasons: List[str] = []
    wcs = tai = None
    wcs_status = tai_status = "unavailable"
    if impact is not None and (occ is None or int(impact) <= int(occ)):
        reasons.append(_reason("impact_first"))
        wcs_status = tai_status = "impact_first"
    elif warn is None or occ is None:
        reasons.append(_reason("no_warning_window" if warn is None else "no_occurrence"))
        wcs_status = "no_window"
        tai_status = "no_window"
    else:
        dt = (int(occ) - int(warn)) / fps
        if dt <= 0:
            reasons.append(_reason("insufficient_time"))
            wcs_status = tai_status = "insufficient_time"
        else:
            ac_w, ac_o = rows[idx[int(warn)]]["a_c"], rows[idx[int(occ)]]["a_c"]
            wcs = round(-(ac_o - ac_w) / dt, 6)
            wcs_status = "ok"
            if float(t_react) <= 0:
                tai_status = "t_r_invalid"
                reasons.append(_reason("t_r_invalid"))
            else:
                tai = round(dt / float(t_react), 6)
                tai_status = "ok"
    # criterion_lrp：紧急可避的最后一帧
    lrp = None
    lrp_status = "ok"
    lrp_reason = None
    if impact is not None:
        lrp_status, lrp_reason = "impact_first", _reason("impact_first")
    else:
        avoidable = [r["frame"] for r in rows if r["a_e"] >= 1.0 - float(epsilon) - 1e-12]
        if occ is None:
            lrp_status = "censored"
            lrp_reason = _reason("censored")
        elif not avoidable:
            lrp_status = "unavailable"
            lrp_reason = _reason("no_frame_emergency_avoidable")
        else:
            before = [f for f in avoidable if f < int(occ)]
            if not before:
                lrp_status = "unavailable"
                lrp_reason = _reason("no_frame_emergency_avoidable")
            else:
                lrp = int(max(before))
    status = "ok" if (lrp is not None and wcs_status == "ok" and tai_status == "ok") else "partial"
    return {"schema_version": TEMPORAL_VERSION, "status": status,
            "fps": fps, "epsilon": float(epsilon), "t_react": float(t_react),
            "series": rows,
            "boundaries": {"first_warning": warn, "first_danger": first["danger"],
                           "first_occurrence": occ, "impact": impact,
                           "last_frame": rows[-1]["frame"]},
            "wcs": wcs, "wcs_status": wcs_status,
            "tai": tai, "tai_status": tai_status,
            "criterion_lrp": lrp, "criterion_lrp_status": lrp_status,
            "criterion_lrp_reason": lrp_reason,
            "execution_window": (None if lrp is None else
                                 {"last_executable_frame": lrp,
                                  "note": "p10 保守分位数的执行窗口由 lrp_forecast 给出"}),
            "reasons": reasons}


def assess_execution_window(series: Sequence[Dict[str, Any]],
                            forecast: Optional[Dict[str, Any]] = None,
                            pu_max: float = 0.25, resid_max: float = 3.0,
                            a_c_drop_max: float = 0.6) -> Dict[str, Any]:
    """不确定性增大时重估窗口；无有效窗口返回 null+reason，不沿用旧 LRP。"""
    if not series:
        return {"valid": False, "reason": "empty_series", "recheck": True}
    blocking: List[str] = []      # 影响"有没有执行窗口"
    recheck: List[str] = []       # 只要求重估，不直接否决
    last = series[-1]
    if float(last.get("p_hit0", 0.0)) <= 1e-9 and float(last.get("a_c", 1.0)) >= 1.0:
        blocking.append("no_risk_in_window")
    if forecast:
        if forecast.get("abstain"):
            blocking.append("forecast_abstain")
        pu = forecast.get("p_unknown")
        if pu is not None and float(pu) > float(pu_max):
            blocking.append("p_unknown_above_threshold")
        resid = forecast.get("resid")
        if resid is not None and float(resid) > float(resid_max):
            blocking.append("forecast_residual_above_threshold")
    if len(series) >= 2:
        drop = float(series[0].get("a_c", 1.0)) - float(last.get("a_c", 1.0))
        if drop > float(a_c_drop_max):
            recheck.append("a_c_dropped_fast")
    valid = not blocking
    return {"valid": bool(valid),
            "reason": None if valid else ",".join(blocking),
            "recheck": bool(blocking or recheck),
            "recheck_reasons": recheck,
            "note": "无有效执行窗口时进入保守处置（AEB/减速），不继续沿用旧 LRP"}
