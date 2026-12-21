#!/usr/bin/env python
"""Single v8 checkpoint trained on inD/rounD/highD/exiD together."""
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

import avf_config as C  # noqa: E402
from experiments.prediction import training_data as TD  # noqa: E402
from experiments.prediction.model_v8 import GraphGRUCTRV, MODEL_FORMAT_V8, MODEL_TYPE_V8  # noqa: E402
from train_v8 import _split, _samples, _loss, _eval, DT, HZ, TF  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="inD,rounD,highD,exiD")
    ap.add_argument("--recordings", type=int, default=12)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--stride", type=int, default=300)
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = C.load_config()
    names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    tr, va, te = [], [], []
    split = {}
    for ds in names:
        sp = _split(ds, cfg, args.recordings)
        split[ds] = sp
        a = _samples(ds, sp["train"], cfg, args.samples, args.stride, args.history)
        b = _samples(ds, sp["val"], cfg, args.samples, args.stride, args.history)
        c = _samples(ds, sp["test"], cfg, args.samples, args.stride, args.history)
        for s in a + b + c:
            s.meta["dataset"] = ds
        tr += a; va += b; te += c
        print(ds, "train/val/test", len(a), len(b), len(c), flush=True)
    print("total", len(tr), len(va), len(te), flush=True)
    if not tr:
        return 1
    model = GraphGRUCTRV(k_modes=6, d=64, future_len=TF, dt=DT,
                         use_cov=True, n_domains=4)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = np.random.RandomState(ep).permutation(len(tr))
        tot = {"nll": 0.0, "ade": 0.0, "ce": 0.0, "ctrl": 0.0, "p_u": 0.0}
        nb = 0
        for bi in range(0, len(order), 8):
            ss = [tr[i] for i in order[bi:bi + 8]]
            b = TD.batch_tensors(ss)
            loss, parts = _loss(model, b, ss)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            for k in tot:
                tot[k] += parts[k]
            nb += 1
        msg = "epoch %2d nll %.2f ade %.3f ce %.3f p_u %.2f" % (
            ep, tot["nll"] / nb, tot["ade"] / nb, tot["ce"] / nb, tot["p_u"] / nb)
        if va:
            vm = _eval(model, va, HZ, DT)
            msg += " | val ADE %.3f" % vm.get("min_ade_m", -1)
            if best is None or vm.get("min_ade_m", 1e9) < best:
                best = vm.get("min_ade_m")
        print(msg, flush=True)
    per = {}
    for ds in names:
        ss = [s for s in te if s.meta.get("dataset") == ds]
        if ss:
            per[ds] = _eval(model, ss, HZ, DT)
    print("per_dataset", json.dumps(per, ensure_ascii=False))
    os.makedirs(args.out, exist_ok=True)
    torch.save({"format": MODEL_FORMAT_V8, "signature": {
        "type": MODEL_TYPE_V8, "d": 64, "k_modes": 6, "future_len": TF,
        "dt": DT, "node_dim": 14, "base": "ca", "datasets": names,
        "cov": True, "domains": 4},
        "state_dict": model.state_dict(),
        "meta": {"epoch": args.epochs, "datasets": names, "split": split,
                 "preprocess": {"dt_pred": DT, "horizon_s": HZ},
                 "test": per}}, os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"datasets": names, "split": split, "test": per}, fh,
                  ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
