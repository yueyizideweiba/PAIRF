# -*- coding: utf-8 -*-
"""LRP 三种口径（Stage 4）：criterion_lrp / lrp_forecast / gt_lrp。

三者不能互相覆盖
----------------
* `criterion_lrp`：当前判据（A_e ≥ 1−ε 的最后一帧）——来自 `temporal.evaluate_sequence`；
* `lrp_forecast`：只用**当时及历史**信息预测未来 LRP 分布（p10/p50/p90 + 残差 + abstain）；
* `gt_lrp`：离线用完整轨迹回算的标签，只用于评测。

时间坐标约定：帧号；`p10 ≤ p50 ≤ p90`（以帧/秒表示时间时，越早数值越小）。
右删失（窗口结束仍未发生）或无碰撞 → 状态 `censored`/`no_event`，**不给假 LRP**。
执行策略默认 p10；p50/p90 只作后验展示。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

LRP_VERSION = "lrp-three-views/1.0.0"
EXECUTION_QUANTILE = "p10"


def _as_forecast(prior: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not prior:
        return {"status": "unavailable", "reason": "no_forecast", "p10": None,
                "p50": None, "p90": None, "resid": None, "abstain": True}
    if prior.get("abstain"):
        return {"status": "abstain", "reason": prior.get("reason") or "insufficient_samples",
                "p10": None, "p50": None, "p90": None,
                "resid": prior.get("resid"), "abstain": True}
    p10, p50, p90 = prior.get("t_lrp_p10"), prior.get("t_lrp_p50"), prior.get("t_lrp_p90")
    if p50 is None:
        return {"status": "unavailable", "reason": "p50_missing", "p10": p10, "p50": None,
                "p90": p90, "resid": prior.get("resid"), "abstain": True}
    if p10 is not None and p90 is not None and not (float(p10) <= float(p50) <= float(p90)):
        return {"status": "inconsistent_quantiles",
                "reason": "要求 p10 ≤ p50 ≤ p90（实际 %.2f/%.2f/%.2f）"
                          % (float(p10), float(p50), float(p90)),
                "p10": p10, "p50": p50, "p90": p90,
                "resid": prior.get("resid"), "abstain": True}
    return {"status": "ok", "p10": p10, "p50": p50, "p90": p90,
            "resid": prior.get("resid"), "abstain": False,
            # 分位数的来源：参数敏感性（t_r/cap 扫参的 min/max）不是后验分位数
            "quantile_source": prior.get("quantile_source", "param_sensitivity"),
            "confidence": prior.get("confidence"),
            "execution": {"quantile": EXECUTION_QUANTILE,
                          "frame": p10,
                          "note": "默认用 p10（保守）；p50/p90 仅后验展示"}}


def _as_gt(gt: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not gt:
        return {"status": "unavailable", "reason": "no_ground_truth", "frame": None}
    if gt.get("lrp") is not None:
        return {"status": "ok", "frame": int(gt["lrp"]),
                "first_contact": gt.get("first_contact")}
    if gt.get("first_contact") is not None:
        return {"status": "no_event", "reason": "有碰撞但无可规避帧", "frame": None,
                "first_contact": gt.get("first_contact")}
    return {"status": "censored", "reason": "窗口内未发生碰撞（右删失）", "frame": None}


def assemble(criterion: Optional[int], criterion_status: Optional[str],
             criterion_reason: Optional[str], forecast_prior: Optional[Dict[str, Any]],
             gt: Optional[Dict[str, Any]], horizon_frames: Optional[int] = None
             ) -> Dict[str, Any]:
    fc = _as_forecast(forecast_prior)
    g = _as_gt(gt)
    out = {"schema_version": LRP_VERSION,
           "criterion_lrp": criterion,
           "criterion_lrp_status": criterion_status or ("ok" if criterion is not None
                                                        else "unavailable"),
           "criterion_lrp_reason": criterion_reason,
           "lrp_forecast": fc,
           "gt_lrp": g,
           "fields_note": "三个字段口径不同，禁止互相覆盖；评测只用 gt_lrp，执行用 "
                          "criterion_lrp 或 lrp_forecast.execution.frame（p10）"}
    # 一致性检查（仅诊断，不改数）：forecast 的 p50 与 criterion 的差
    if criterion is not None and fc.get("status") == "ok" and fc.get("p50") is not None:
        out["diagnostics"] = {"forecast_p50_minus_criterion":
                              round(float(fc["p50"]) - float(criterion), 3),
                              "note": "负值=预测更早（更保守）"}
    if horizon_frames is not None:
        out["horizon_frames"] = int(horizon_frames)
    return out


def check_quantiles(fc: Dict[str, Any], atol: float = 1e-9) -> Dict[str, Any]:
    """独立校验器：以帧/秒为时间坐标时 p10≤p50≤p90。"""
    if fc.get("status") != "ok":
        return {"ok": False, "reason": "status=%s" % fc.get("status")}
    p10, p50, p90 = fc.get("p10"), fc.get("p50"), fc.get("p90")
    ok = (p10 is None or p50 is None or float(p10) <= float(p50) + atol) and \
         (p50 is None or p90 is None or float(p50) <= float(p90) + atol)
    return {"ok": bool(ok), "p10": p10, "p50": p50, "p90": p90,
            "reason": None if ok else "quantile_order_violation"}


class ContextSource:
    """`OnlineContext` → `lrp_forecast.PoseSource` 的最小适配器。

    只用当前及历史帧；不提供 `first_contact()`（在线拿不到 GT），
    因此 `forecast_lrp` 只能按历史 a_req 曲线外推。
    """

    def __init__(self, ctx):
        self.ctx = ctx
        self.fps = float(getattr(ctx, "fps", 10.0) or 10.0)
        self._frames = tuple(int(f) for f in sorted(getattr(ctx, "history_frames", ())) 
                             if int(f) <= int(ctx.frame))

    def keys(self):
        return [int(t) for t in self.ctx.tracks]

    def frames(self):
        return list(self._frames)

    def pose(self, key, frame):
        import numpy as np
        st = (self.ctx.tracks.get(int(key)) or {}).get(int(frame))
        if st is None:
            return None
        from lrp_forecast import pose_from_xz_yaw
        return pose_from_xz_yaw(float(st.position[0]), float(st.position[1]),
                                float(st.yaw))

    def dims(self, key):
        st = (self.ctx.tracks.get(int(key)) or {}).get(int(self.ctx.frame))
        return list(st.dimensions) if st is not None else [2.0, 1.6, 4.5]

    def first_contact(self):
        return None

