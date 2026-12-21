#!/usr/bin/env python
"""Long-enough KG corrector smoke: 80 contiguous frames with fixed participants.

The normal runner uses 1-frame windows; corrector needs >=20 realized samples.
This builds a genuine 80-frame sequence on one recording and runs KGP.run.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from experiments import levelx_adapter as LA  # noqa: E402
from experiments.kg_correction import pipeline as KGP  # noqa: E402
from experiments.prediction import baselines as BL  # noqa: E402
from experiments.solver import action_conditioned_solver as ACS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="rounD")
    ap.add_argument("--recording", type=int, default=0)
    ap.add_argument("--start", type=int, default=1600)
    ap.add_argument("--frames", type=int, default=80)
    ap.add_argument("--ego", type=int, default=342)
    args = ap.parse_args()
    cfg = C.load_config()
    ddir = REG.resolve_data_dir(args.dataset, cfg)
    sol = dict(cfg["solver"])
    wins, preds = [], {}
    fixed = None
    for f in range(args.start, args.start + args.frames):
        try:
            w = LA.build_window(args.dataset, args.recording, f, args.ego,
                                history_frames=20, future_frames=75,
                                data_dir=ddir, config=cfg, require_future=False)
        except Exception as exc:  # noqa: BLE001
            print("stop at", f, repr(exc)); break
        c = w.online_context()
        if fixed is None:
            fixed = [int(t) for t in c.tracks
                     if (c.tracks.get(int(t)) or {}).get(f) is not None][:5]
            print("fixed participants", fixed)
        ids = [t for t in fixed if (c.tracks.get(t) or {}).get(f) is not None]
        if not ids:
            continue
        preds[f] = {t: BL.predict_baseline(c, "cv_baseline",
                                           horizon_s=float(sol["horizon_s"]), dt=0.2)
                    for t in ids}
        wins.append(w)
    print("frames for KGP", len(wins))
    params = sol

    def solve(c, b, eps):
        return ACS.solve(c, b, params, horizon_s=float(sol["horizon_s"]), dt=0.2,
                         epsilon=eps, samples_per_mode=1, min_samples=1)
    kg = KGP.run(wins, preds, solve_fn=solve, params=params,
                 base_epsilon=float(sol["epsilon"]))
    print("status", kg["status"], "n_frames", kg["n_frames"],
          "events", len(kg["events"]), "epsilon_final", kg["epsilon_final"])
    print("evidence_stats", {k: {"n": v.get("n"), "resid": v.get("resid")}
                             for k, v in kg["evidence_stats"].items()})
    corr = [(r["frame"], k, v.get("status"), v.get("reason"))
            for r in kg["records"] for k, v in (r.get("corrections") or {}).items()
            if v.get("status") == "ok"]
    print("corrections_ok", len(corr), corr[:5])
    print("guards", kg["guards"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
