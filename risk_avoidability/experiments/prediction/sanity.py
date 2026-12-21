# -*- coding: utf-8 -*-
"""Physical sanity guard for trajectory prediction outputs.

This is the global brake before Stage 03: a prediction that violates speed,
acceleration or displacement limits is rejected instead of letting the solver
receive a 900 m frame.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional

PREDICTION_SANITY_VERSION = "prediction-sanity/1.0.0"


class PredictionSanityError(RuntimeError):
    def __init__(self, reason: str, detail: Optional[Dict[str, Any]] = None):
        self.reason = str(reason)
        self.detail = dict(detail or {})
        super().__init__("[prediction_sanity] %s %s" % (self.reason, self.detail))


def check_batch(batch, ctx=None, max_speed_mps: float = 60.0,
                max_accel_mps2: float = 200.0,
                max_total_m: Optional[float] = None,
                dt: Optional[float] = None) -> Dict[str, Any]:
    dt = float(dt if dt is not None else getattr(batch, "dt", 0.2))
    horizon = float(getattr(batch, "horizon_s", 5.0))
    if max_total_m is None:
        max_total_m = max_speed_mps * horizon * 1.5 + 10.0
    worst = {"max_step_m": 0.0, "max_speed_mps": 0.0, "max_accel_mps2": 0.0,
             "max_total_m": 0.0}
    for m in getattr(batch, "modes", []):
        xy = m.xy
        if not xy:
            raise PredictionSanityError("empty_mode", {"mode": getattr(m, "mode_id", -1)})
        prev_v = None
        for i in range(1, len(xy)):
            dx = math.hypot(float(xy[i][0]) - float(xy[i - 1][0]),
                            float(xy[i][1]) - float(xy[i - 1][1]))
            v = dx / max(1e-9, dt)
            worst["max_step_m"] = max(worst["max_step_m"], dx)
            worst["max_speed_mps"] = max(worst["max_speed_mps"], v)
            if prev_v is not None:
                worst["max_accel_mps2"] = max(worst["max_accel_mps2"],
                                              abs(v - prev_v) / max(1e-9, dt))
            prev_v = v
        total = math.hypot(float(xy[-1][0]) - float(xy[0][0]),
                           float(xy[-1][1]) - float(xy[0][1]))
        worst["max_total_m"] = max(worst["max_total_m"], total)
        if not all(math.isfinite(float(p[0])) and math.isfinite(float(p[1]))
                   for p in xy):
            raise PredictionSanityError("non_finite", {"mode": getattr(m, "mode_id", -1)})
        if worst["max_speed_mps"] > max_speed_mps * 1.5:
            raise PredictionSanityError("speed_limit", {"max_speed_mps": round(worst["max_speed_mps"], 3),
                                                        "limit": max_speed_mps})
        if worst["max_accel_mps2"] > max_accel_mps2:
            raise PredictionSanityError("accel_limit", {"max_accel_mps2": round(worst["max_accel_mps2"], 3),
                                                        "limit": max_accel_mps2})
        if total > max_total_m:
            raise PredictionSanityError("displacement_limit",
                                        {"total_m": round(total, 3), "limit": round(max_total_m, 3)})
    return {"schema_version": PREDICTION_SANITY_VERSION, "ok": True,
            "limits": {"max_speed_mps": max_speed_mps,
                       "max_accel_mps2": max_accel_mps2,
                       "max_total_m": max_total_m}, "worst": worst}
