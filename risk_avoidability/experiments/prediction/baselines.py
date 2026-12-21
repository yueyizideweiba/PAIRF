# -*- coding: utf-8 -*-
"""显式对照基线：`cv_baseline` / `ca_baseline`（Stage 2）。

它们**不是**模型结果：响应里 `model_type` 直言是 baseline、`calibration_id=None`、
`warnings` 里写明"p_unknown 未校准，仅作管线对照"。绝不允许默认顶替 `gnn_multimodal`。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from .predictor import PREDICTION_SCHEMA, PredictionBatch, TrajectoryMode

BASELINE_TYPES = ("cv_baseline", "ca_baseline")


def predict_baseline(ctx, model_type: str = "cv_baseline", horizon_s: float = 3.0,
                     dt: float = 0.1, sigma0_m: float = 0.3, sigma_v_mps: float = 0.4
                     ) -> PredictionBatch:
    if model_type not in BASELINE_TYPES:
        raise ValueError("未知基线 %r" % (model_type,))
    if hasattr(ctx, "future_ground_truth"):
        raise ValueError("baseline 只接受 OnlineContext")
    ego = int(ctx.ego_id)
    st = (ctx.tracks.get(ego) or {}).get(int(ctx.frame))
    if st is None:
        raise ValueError("ego 在当前帧不可见")
    tf = int(round(float(horizon_s) / float(dt)))
    t = np.arange(1, tf + 1, dtype=np.float64) * float(dt)
    px, pz = float(st.position[0]), float(st.position[1])
    vx, vz = float(st.velocity[0]), float(st.velocity[1])
    ax = az = 0.0
    if model_type == "ca_baseline":
        ax, az = float(st.acceleration[0]), float(st.acceleration[1])
    xs = px + vx * t + 0.5 * ax * t * t
    zs = pz + vz * t + 0.5 * az * t * t
    xy = [[float(x), float(z)] for x, z in zip(xs, zs)]
    sigma = float(sigma0_m + sigma_v_mps * float(horizon_s))
    from .predictor import _anisotropic_cov
    batch = PredictionBatch(
        model_type=model_type, checkpoint_id=None, calibration_id=None,
        dataset=str(getattr(ctx, "dataset", "unknown")),
        recording_id=int(getattr(ctx, "recording_id", -1)), ego_id=ego,
        frame=int(ctx.frame), horizon_s=float(horizon_s), dt=float(dt), k=1,
        coordinate_transform={"origin": [px, pz], "yaw": float(st.yaw),
                              "scale_m": 1.0, "frame": "world_xz"},
        modes=[TrajectoryMode(mode_id=0, xy=xy, prob=1.0, sigma_m=sigma,
                              cov_xy=_anisotropic_cov(xy, sigma), source=model_type)],
        p_unknown=0.0,
        provenance={"schema_version": PREDICTION_SCHEMA, "kind": "baseline",
                    "note": "运动学外推基线：用于管线调试与对照，不是学习模型结果"},
        warnings=["baseline：p_unknown 恒为 0 且未校准，仅作对照，不代表模型能力"])
    batch.check()
    return batch


def predict(ctx, model_type: str = "cv_baseline", **kwargs) -> PredictionBatch:
    return predict_baseline(ctx, model_type=model_type, **kwargs)
