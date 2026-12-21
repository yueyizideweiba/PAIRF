#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Same-QTP Ru-Prob baseline for the 168-window benchmark.

The score follows the 3 m center-distance kernel and exponential time weighting
used by the shared-input Ru-Prob baseline in the revision study: for every
neighbor, the weighted Gaussian proximity to the ego's straight-line coasting
position is evaluated at 25 Hz and maximized over time; the scene score is the
maximum over neighbors.  Six QTP modes and the QTP miss mass are used, with the
miss mass represented by a constant-velocity mode.

The script intentionally computes only this baseline.  It reuses the cases and
frames already present in runs/benchmark/cpool, so it can be joined to the
existing per-frame results without recomputing the proposed method or the
classic baselines.

Run one shard per process (grouped case order keeps the recording cache warm):
    python tools/ru_prob_baseline.py --shard 0 --shards 6 \
        --out runs/benchmark/ru_prob/shard_0.json
"""
from __future__ import annotations

import argparse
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

# Dataset folders are local copies under highD_inD_exiD_rounD/.
DATA = os.path.join(ROOT, "highD_inD_exiD_rounD")
os.environ.setdefault("AVF_DATA_HIGHD", os.path.join(DATA, "highD-dataset", "highD-dataset-v1.0", "data"))
os.environ.setdefault("AVF_DATA_IND", os.path.join(DATA, "inD-dataset", "data"))
os.environ.setdefault("AVF_DATA_ROUND", os.path.join(DATA, "rounD-dataset", "data"))
os.environ.setdefault("AVF_DATA_EXID", os.path.join(DATA, "exiD-dataset", "data"))
os.environ.setdefault("RISK_REPO_ROOT", ROOT)

TIMES = np.arange(1, 76) / 25.0
BASE_T = np.arange(1, 16) * 0.2
WEIGHT = np.exp(-0.1 * TIMES)


def ru_score(ego, targets, batches):
    e0 = np.asarray(ego.position, dtype=float)
    ev = np.asarray(ego.velocity, dtype=float)
    ego_pos = e0[None, :] + TIMES[:, None] * ev[None, :]
    best = 0.0
    for st, batch in zip(targets, batches):
        p0 = np.asarray(st.position, dtype=float)
        tv = np.asarray(st.velocity, dtype=float)
        mass = np.zeros_like(TIMES)
        for m in batch.modes:
            anchors = np.vstack([p0[None, :], np.asarray(m.xy, dtype=float)])
            pos = np.stack([np.interp(TIMES, np.r_[0.0, BASE_T], anchors[:, j])
                            for j in range(2)], axis=1)
            d2 = ((pos - ego_pos) ** 2).sum(axis=1)
            mass += float(m.prob) * np.exp(-d2 / 18.0)
        if batch.p_unknown > 0:
            pos = p0[None, :] + TIMES[:, None] * tv[None, :]
            d2 = ((pos - ego_pos) ** 2).sum(axis=1)
            mass += float(batch.p_unknown) * np.exp(-d2 / 18.0)
        best = max(best, float(np.max(WEIGHT * mass)))
    return best


def load_cases():
    out = []
    seen = set()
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

    qtp = PredictorQTP(os.path.join(ROOT, "runs", "models", "qtp.pt"),
                       horizon_s=3.0, dt=0.2, max_hist=12)
    cfg = C.load_config()
    cases = load_cases()
    n = len(cases)
    lo = (a.shard * n) // a.shards
    hi = ((a.shard + 1) * n) // a.shards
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
                pids = [t for d, t in sorted(near) if d <= 60.0][:5]
                if len(pids) != int(row.get("n_part", len(pids))):
                    # The stored row was produced under the same selection rule; keep the
                    # check visible but do not silently change the evaluated sample.
                    print("  neighbor mismatch", ds, rid, ego, f, len(pids), row.get("n_part"))
                targets = [ctx.tracks[p][f] for p in pids]
                batches = [qtp.predict(dataclasses.replace(ctx, ego_id=int(p))) for p in pids]
                rows.append({"frame": f, "s_ru": round(ru_score(est, targets, batches), 8),
                             "n_part": len(pids)})
            except Exception as exc:  # noqa: BLE001
                print("  skip", ds, rid, ego, f, repr(exc))
        out.append({"dataset": ds, "recording": rid, "ego": ego, "start": int(case["start"]),
                    "rows": rows})
        if (ci + 1) % 5 == 0:
            print("shard %d/%d case %d/%d elapsed %.1f s"
                  % (a.shard, a.shards, ci + 1, len(cases), time.time() - t_all), flush=True)

    out_path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"cases": out}, f, ensure_ascii=False)
    print("wrote", out_path, "cases", len(out), "rows", sum(len(c["rows"]) for c in out),
          "elapsed", round(time.time() - t_all, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
