#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Same-QTP GLR-C baseline on the 168-window benchmark.

Implementation of the conditional Gaussian quadrature readout used by the
shared-input GLR-C baseline in the revision study: five spatial offsets of the
target OBB, 24 Gauss-Legendre time nodes, 32 spatial nodes, and a five-point
spatial union.  The v2 predictor has eight modes plus a CV miss branch; the v1
QTP has six modes plus p_unknown, so two zero-weight modes are added and
p_unknown is used as the miss branch.  This is a baseline recomputation, not
the proposed method.

Run one shard per process:
    python tools/glrc_baseline.py --shard 0 --shards 6 \
        --out runs/benchmark/glrc/shard_0.json
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import glob
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "highD_inD_exiD_rounD")
os.environ.setdefault("AVF_DATA_HIGHD", os.path.join(DATA, "highD-dataset", "highD-dataset-v1.0", "data"))
os.environ.setdefault("AVF_DATA_IND", os.path.join(DATA, "inD-dataset", "data"))
os.environ.setdefault("AVF_DATA_ROUND", os.path.join(DATA, "rounD-dataset", "data"))
os.environ.setdefault("AVF_DATA_EXID", os.path.join(DATA, "exiD-dataset", "data"))
os.environ.setdefault("RISK_REPO_ROOT", ROOT)


def v2_preds(batch):
    """Eight v2 mode slots, covariance profiles, and nine probabilities."""
    xy = np.asarray([m.xy for m in batch.modes], dtype=float)
    cv = np.asarray([m.meta["cov_profile"]["cov"] for m in batch.modes], dtype=float)
    # QTP v1 has six modes; pad to eight with two zero-weight copies of mode 0.
    xy = np.concatenate([xy, xy[:1], xy[:1]], axis=0)
    cv = np.concatenate([cv, cv[:1], cv[:1]], axis=0)
    p = np.asarray([float(m.prob) for m in batch.modes] + [0.0, 0.0, float(batch.p_unknown)])
    return xy, cv, p


def glrc_scores(es, targets, preds, order=32, time_order=24):
    import torch
    from numpy.polynomial.legendre import leggauss
    from experiments.solver import comparison

    t, weights = leggauss(time_order)
    times = 1.5 * (t + 1.0)
    weights = 1.5 * weights
    P, d, _ = comparison.prepare(es, targets, preds, times, hold=True)
    B, K, T, _ = P.shape
    Pt = torch.as_tensor(P, dtype=torch.float64).permute(0, 2, 1, 3).contiguous()
    dt = torch.as_tensor(d, dtype=torch.float64)
    nodes_np, wnodes_np = leggauss(order)
    nodes = torch.as_tensor(nodes_np, dtype=torch.float64)
    wnodes = torch.as_tensor(wnodes_np, dtype=torch.float64)
    # (m, v) for the five spatial offsets in comparison.cu.
    mvals = torch.tensor([0., 1., 1., -1., -1.], dtype=torch.float64)
    vvals = torch.tensor([0., 1., -1., 1., -1.], dtype=torch.float64)
    wtime = torch.as_tensor(weights, dtype=torch.float64)
    out = np.zeros(B, dtype=float)
    for bi in range(B):
        Pb = Pt[bi]  # T,K,13
        x0 = Pb[:, :, 0] - dt[bi, 0][:, None]
        y0 = Pb[:, :, 1]
        sx = Pb[:, :, 2]
        bpar = Pb[:, :, 3]
        dpar = Pb[:, :, 4]
        sy = Pb[:, :, 5]
        prob = Pb[:, :, 6]
        l = Pb[:, :, 7]
        wrel = Pb[:, :, 8]
        xj = (x0[:, None, :]
              + mvals[None, :, None] * Pb[:, :, 9][:, None, :]
              + vvals[None, :, None] * Pb[:, :, 11][:, None, :])
        yj = (y0[:, None, :]
              + mvals[None, :, None] * Pb[:, :, 10][:, None, :]
              + vvals[None, :, None] * Pb[:, :, 12][:, None, :])
        out_mask = ((torch.abs(xj) > l[:, None, :] + 8 * sx[:, None, :]) |
                    (torch.abs(yj) > wrel[:, None, :] + 8 * sy[:, None, :]))
        in_mask = ((torch.abs(xj) + 8 * sx[:, None, :] < l[:, None, :]) &
                   (torch.abs(yj) + 8 * sy[:, None, :] < wrel[:, None, :]))
        lo = torch.clamp((-l[:, None, :] - xj) / sx[:, None, :], min=-8.0)
        hi = torch.clamp((l[:, None, :] - xj) / sx[:, None, :], max=8.0)
        u = 0.5 * ((hi - lo)[..., None] * nodes + (hi + lo)[..., None])
        z = torch.abs(yj[..., None] + bpar[:, None, :, None] * u)
        f = 0.7071067811865475 / dpar[:, None, :, None]
        ww = wrel[:, None, :, None]
        terms = torch.exp(-0.5 * u * u) * (torch.erfc((z - ww) * f) - torch.erfc((z + ww) * f))
        val = torch.sum(terms * wnodes[None, None, None, :], dim=-1)
        rect = torch.clamp(val * (hi - lo) * 0.25 * 0.3989422804014327, max=1.0)
        rect = torch.where(out_mask, torch.zeros_like(rect), rect)
        rect = torch.where(in_mask, torch.ones_like(rect), rect)
        mass = torch.sum(prob[:, None, :] * rect, dim=2)  # T,J
        free = torch.prod(torch.clamp(1.0 - mass, min=0.0), dim=1)
        sc = torch.sum(wtime * (1.0 - free) / torch.clamp(free, min=1e-15), dim=0)
        out[bi] = float(-torch.expm1(-sc).cpu().numpy())
    return out


def load_cases():
    out, seen = [], set()
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "benchmark", "cpool", "*.json"))):
        doc = json.load(open(p, encoding="utf-8"))
        for c in doc.get("cases", []):
            k = (c["dataset"], int(c["recording"]), int(c["ego"]), int(c["start"]))
            if k in seen:
                continue
            seen.add(k)
            out.append(c)
    out.sort(key=lambda c: (c["dataset"], int(c["recording"]), int(c["ego"]), int(c["start"])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    import avf_config as C
    from experiments import dataset_registry as REG, levelx_adapter as LA
    from experiments.prediction.predictor_qtp import PredictorQTP
    from experiments.prediction import conformal as CF

    qtp = PredictorQTP(os.path.join(ROOT, "runs", "models", "qtp.pt"),
                       horizon_s=3.0, dt=0.2, max_hist=12)
    cal = CF.load(os.path.join(ROOT, "runs", "models", "conformal_qtp.json"))
    cfg = C.load_config()
    cases = load_cases()
    lo = (a.shard * len(cases)) // a.shards
    hi = ((a.shard + 1) * len(cases)) // a.shards
    cases = cases[lo:hi]
    if a.limit:
        cases = cases[:a.limit]

    out = []
    t_all = time.time()
    for ci, case in enumerate(cases):
        ds = case["dataset"]
        rid, ego = int(case["recording"]), int(case["ego"])
        ddir = REG.resolve_data_dir(ds, cfg)
        rows = []
        for row in case.get("rows", []):
            f = int(row["frame"])
            try:
                win = LA.build_window(ds, rid, f, ego, history_frames=12, future_frames=75,
                                      data_dir=ddir, config=cfg, require_future=False)
                ctx = win.online_context()
                est = ctx.tracks[ego][f]
                near = []
                for tid, tr in ctx.tracks.items():
                    st = tr.get(f)
                    if st is None or int(tid) == ego:
                        continue
                    near.append((math.hypot(st.position[0] - est.position[0],
                                            st.position[1] - est.position[1]), int(tid)))
                pids = [t for dd, t in sorted(near) if dd <= 60.0][:5]
                targets, preds = [], []
                for p in pids:
                    c2 = dataclasses.replace(ctx, ego_id=int(p))
                    batch = qtp.predict(c2)
                    batch, _ = CF.apply_to_batch(copy.deepcopy(batch), cal, group=ds)
                    targets.append(ctx.tracks[p][f])
                    preds.append(v2_preds(batch))
                if not targets:
                    continue
                vals = glrc_scores([est] * len(targets), targets, preds)
                scene = 1.0 - float(np.prod(1.0 - np.clip(vals, 0.0, 1.0)))
                rows.append({"frame": f, "s_glrc": round(scene, 8), "n_part": len(targets)})
            except Exception as exc:  # noqa: BLE001
                print("  skip", ds, rid, ego, f, repr(exc))
        out.append({"dataset": ds, "recording": rid, "ego": ego, "start": int(case["start"]),
                    "rows": rows})
        if (ci + 1) % 5 == 0:
            print("shard %d/%d case %d/%d elapsed %.1f s"
                  % (a.shard, a.shards, ci + 1, len(cases), time.time() - t_all), flush=True)

    path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"cases": out}, f, ensure_ascii=False)
    print("wrote", path, "cases", len(out), "rows", sum(len(c["rows"]) for c in out),
          "elapsed", round(time.time() - t_all, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
