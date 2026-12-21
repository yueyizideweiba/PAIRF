# -*- coding: utf-8 -*-
"""推理编排（Stage 2）：把模型输出组装成 `PredictionBatch`，供评测/校准/前端使用。"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .predictor import assemble_batch
from .training_data import Sample, batch_tensors


def _ctx_like(s: Sample) -> SimpleNamespace:
    return SimpleNamespace(dataset=s.meta.get("dataset"), recording_id=s.meta.get("recording_id"),
                           ego_id=s.meta.get("ego_id"), frame=s.meta.get("frame"))


def model_outputs(model, samples: Sequence[Sample]) -> Dict[str, np.ndarray]:
    import torch
    batch = batch_tensors(samples)
    model.eval()
    with torch.no_grad():
        out = model(batch["node_feat"], batch["node_mask"], batch["edge_index"],
                    batch["edge_feat"], batch["edge_mask"], batch["ego_index"])
    return {k: v.numpy() for k, v in out.items()}


def batches_for_samples(model, samples: Sequence[Sample], horizon_s: float, dt: float,
                        calibration: Optional[Dict[str, Any]] = None,
                        min_mode_prob: float = 0.0,
                        checkpoint_id: Optional[str] = None,
                        safety_cv: bool = False) -> List[Dict[str, Any]]:
    """逐样本组装 PredictionBatch，并附 `gt_xy` 与原始 logits（评测用）。"""
    out = model_outputs(model, samples)
    rows: List[Dict[str, Any]] = []
    for i, s in enumerate(samples):
        batch = assemble_batch(
            _ctx_like(s), s.graph.normalizer, out["traj"][i], out["logits"][i],
            out["log_sigma"][i], model_type="gnn_multimodal",
            checkpoint_id=checkpoint_id, calibration=calibration,
            min_mode_prob=min_mode_prob, horizon_s=horizon_s, dt=dt,
            provenance={"split": s.meta.get("split")})
        from .sanity import check_batch
        check_batch(batch, dt=dt)
        d = batch.to_dict()
        d["gt_xy"] = np.asarray(s.gt_xy, dtype=np.float64).tolist()
        d["_logits"] = [float(x) for x in out["logits"][i]]
        d["_normalizer"] = s.graph.normalizer.to_dict()
        if safety_cv:
            # 安全 CV 模态：不是 GNN 学到的轨迹，而是部署时的确定性保底。
            # 明确写 warning，避免把混合指标冒充纯 v7。
            g = s.graph
            ego = int(g.ego_index)
            vw = np.asarray(g.node_feat[-1, ego, 2:4], dtype=np.float64)
            c, s = math.cos(-float(g.normalizer.yaw)), math.sin(-float(g.normalizer.yaw))
            v = np.asarray([vw[0] * c - vw[1] * s,
                            vw[0] * s + vw[1] * c], dtype=np.float64)
            n = len(d["modes"][0]["xy"]) if d.get("modes") else int(round(horizon_s / dt))
            ts = np.arange(1, n + 1, dtype=np.float64) * float(dt)
            local = v.reshape(1, 2) * ts.reshape(-1, 1)
            world = g.normalizer.from_local(local)
            p = float(min(0.2, max(0.02, float(d.get("p_unknown", 0.0)) * 0.3)))
            d["modes"].append({"mode_id": len(d["modes"]), "xy": world.tolist(),
                               "prob": p, "sigma_m": 1.0,
                               "cov_xy": [[1.0, 0.0], [0.0, 1.0]],
                               "corridor95_m": 2.0, "note": "safety_cv"})
            d["p_unknown"] = max(0.0, float(d.get("p_unknown", 0.0)) - p)
            d["k"] = len(d["modes"])
            d.setdefault("warnings", []).append("safety_cv_mode：CV 保底模态，非 GNN 学习输出")
        rows.append(d)
    return rows
