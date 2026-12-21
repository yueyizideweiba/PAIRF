#!/usr/bin/env python
"""Post-hoc scalar-sigma calibration for a v8 checkpoint (no retraining).

Finds a scale s minimizing Gaussian NLL on val and reports 95% coverage.
Writes cov_calibration.json next to the checkpoint; PredictorV8 applies it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from experiments.prediction import training_data as TD  # noqa: E402
from experiments.prediction.model_v8 import GraphGRUCTRV  # noqa: E402
from train_v8 import _split, _samples  # noqa: E402
import avf_config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", default="inD")
    ap.add_argument("--recordings", type=int, default=33)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--stride", type=int, default=300)
    ap.add_argument("--history", type=int, default=12)
    args = ap.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sig = ck.get("signature") or {}
    model = GraphGRUCTRV(d_node=int(sig.get("node_dim", 14)), d=int(sig.get("d", 64)),
                         k_modes=int(sig.get("k_modes", 6)),
                         future_len=int(sig.get("future_len", 25)),
                         dt=float(sig.get("dt", 0.2)),
                         use_cov=bool(sig.get("cov", False)),
                         n_domains=int(sig.get("domains", 0)))
    model.load_state_dict(ck["state_dict"]); model.eval()
    cfg = C.load_config()
    split = ck.get("meta", {}).get("split") or _split(args.dataset, cfg, args.recordings)
    ss = _samples(args.dataset, split["val"], cfg, args.samples, args.stride, args.history)
    fde, sig_norm = [], []
    with torch.no_grad():
        for i in range(0, len(ss), 32):
            chunk = ss[i:i + 32]
            b = TD.batch_tensors(chunk)
            out = model(b["node_feat"], b["node_mask"], b["edge_index"],
                        b["edge_feat"], b["edge_mask"], b["ego_index"],
                        ego_vel_local=b.get("ego_vel_local"),
                        ego_acc_local=(b.get("ego_acc_local")
                                       if str(sig.get("base", "cv")) == "ca" else None),
                        domain_id=b.get("domain_id"))
            for j, s in enumerate(chunk):
                traj = out["traj"][j].numpy()
                world = s.graph.normalizer.from_local(traj.reshape(-1, 2)).reshape(traj.shape)
                err = np.linalg.norm(world - np.asarray(s.gt_xy)[None], axis=-1)
                fde.append(float(err[:, -1].min()))
                sig_norm.append(float(np.exp(out["log_sigma"][j].numpy()).min()))
    fde = np.asarray(fde); sig_norm = np.asarray(sig_norm)
    scale_m = 84.0  # overwritten by per-sample; conservative default
    # use average scale from the dataset sample set
    scales = [float(s.graph.normalizer.scale_m) for s in ss]
    scale_m = float(np.mean(scales)) if scales else 84.0
    best = None
    for mult in np.linspace(0.2, 8.0, 79):
        s_m = sig_norm * mult * scale_m
        nll = float(np.mean(0.5 * (fde / s_m) ** 2 + np.log(s_m)
                            + 0.5 * math.log(2 * math.pi)))
        cov = float(np.mean(fde <= 1.96 * s_m))
        score = nll + 2.0 * abs(cov - 0.95)
        if best is None or score < best[0]:
            best = (score, float(mult), nll, cov)
    out = {"status": "ok", "sigma_scale": best[1], "nll": best[2],
           "coverage95": best[3], "n": len(ss), "scale_m": scale_m,
           "label": "scalar sigma post-hoc calibration; no covariance head change"}
    path = os.path.join(os.path.dirname(args.checkpoint), "cov_calibration.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("n", len(ss), "sigma_scale", round(best[1], 3), "nll", round(best[2], 3),
          "coverage95", round(best[3], 3), "wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
