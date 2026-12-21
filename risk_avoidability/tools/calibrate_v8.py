#!/usr/bin/env python
"""Fit v8 unknown calibration (temperature + unknown offset + p_u*) on val."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import avf_config as C  # noqa: E402
from experiments.prediction import calibration as CAL  # noqa: E402
from experiments.prediction import training_data as TD  # noqa: E402
from experiments.prediction.model_v8 import GraphGRUCTRV  # noqa: E402
from train_v8 import _split, _samples  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", default="inD")
    ap.add_argument("--recordings", type=int, default=33)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--stride", type=int, default=300)
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--out", default=None)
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
    base = str(sig.get("base", "cv"))
    cfg = C.load_config()
    split = ck.get("meta", {}).get("split") or _split(args.dataset, cfg, args.recordings)
    use_ctx = bool(sig.get("context", False)) or int(sig.get("node_dim", 14)) > 14
    ss = _samples(args.dataset, split["val"], cfg, args.samples, args.stride,
                  args.history, context=use_ctx)
    logits, miss = [], []
    with torch.no_grad():
        for i in range(0, len(ss), 32):
            chunk = ss[i:i + 32]
            b = TD.batch_tensors(chunk)
            out = model(b["node_feat"], b["node_mask"], b["edge_index"],
                        b["edge_feat"], b["edge_mask"], b["ego_index"],
                        ego_vel_local=b.get("ego_vel_local"),
                        ego_acc_local=(b.get("ego_acc_local") if base == "ca" else None),
                        domain_id=b.get("domain_id"))
            for j, s in enumerate(chunk):
                traj = out["traj"][j].numpy()
                world = s.graph.normalizer.from_local(traj.reshape(-1, 2)).reshape(traj.shape)
                err = np.linalg.norm(world - np.asarray(s.gt_xy)[None], axis=-1)
                logits.append(out["logits"][j].numpy().tolist())
                miss.append(bool(float(err[:, -1].min()) > 2.0))
    cal = CAL.fit_unknown(logits, miss, calibration_split="val")
    out = args.out or os.path.join(os.path.dirname(args.checkpoint), "unknown_calibration.json")
    CAL.save(out, cal)
    print("val n", len(ss), "miss_rate", round(float(np.mean(miss)), 4),
          "cal status", cal.get("status"), "p_u_star", cal.get("p_u_star"),
          "brier", cal.get("brier"))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
