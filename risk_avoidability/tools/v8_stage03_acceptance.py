#!/usr/bin/env python
"""Stage03 risk acceptance for per-dataset v8: phase, LRP, risk field."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from experiments.prediction import training_data as TD  # noqa: E402
from experiments.prediction.predictor_v8 import PredictorV8  # noqa: E402
from experiments.outputs import spatial as SP  # noqa: E402
from experiments.solver import action_conditioned_solver as ACS  # noqa: E402

CKPT = {
    "inD": "output/experiments/multimodal/inD-v8-pu/model.pt",
    "rounD": "output/experiments/multimodal/rounD-v8/model.pt",
    "highD": "output/experiments/multimodal/highD-v8-ca/model.pt",
    "exiD": "output/experiments/multimodal/exiD-v8/model.pt",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="inD,rounD,highD,exiD")
    ap.add_argument("--recordings", type=int, default=2)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--out", default="/tmp/v8_stage03_acceptance.json")
    args = ap.parse_args()
    cfg = C.load_config()
    sol = dict(cfg["solver"])
    sol["epsilon"] = float(sol.get("epsilon", 0.05))
    rows = {}
    for ds in [x for x in args.datasets.split(",") if x]:
        ck = os.path.join(ROOT, CKPT[ds])
        if not os.path.isfile(ck):
            rows[ds] = {"status": "unavailable", "reason": "checkpoint_missing"}
            continue
        p = PredictorV8(ck, horizon_s=5.0, dt=0.2, max_hist=12)
        recs = REG.list_recordings(ds, config=cfg)[:args.recordings]
        ds_rows = []
        for rid in recs:
            try:
                wins = TD.windows_for_recording(ds, int(rid), config=cfg,
                                                n_samples=args.frames, stride=300,
                                                history_frames=12, horizon_s=5.0)
            except Exception as exc:  # noqa: BLE001
                ds_rows.append({"recording": int(rid), "status": "error",
                                "reason": repr(exc)})
                continue
            for w in wins:
                ctx = w.online_context()
                preds = {}
                for tid in list(ctx.tracks)[:8]:
                    try:
                        preds[int(tid)] = p.predict(dataclasses.replace(ctx, ego_id=int(tid)))
                    except Exception:
                        pass
                try:
                    r = ACS.solve(ctx, {k: v for k, v in preds.items()
                                        if k != ctx.ego_id}, sol,
                                  horizon_s=5.0, dt=0.2, samples_per_mode=1,
                                  min_samples=1)
                except Exception as exc:  # noqa: BLE001
                    ds_rows.append({"recording": int(rid), "frame": ctx.frame,
                                    "status": "solver_error", "reason": repr(exc)})
                    continue
                lrp = None
                try:
                    from experiments.outputs import physical_lrp as PL
                    lrp = PL.compute(ctx, preds, a_max=6.0, t_delay=0.3, dt=0.2)
                    lrp = {"status": lrp.get("status"),
                           "lrp_probability": lrp.get("lrp_probability"),
                           "earliest_s": lrp.get("earliest_s"),
                           "method": lrp.get("method")}
                except Exception as exc:  # noqa: BLE001
                    lrp = {"status": "error", "reason": repr(exc)}
                field = None
                try:
                    field = SP.evaluate_spatial(ctx, preds, sol, half_m=6.0, res_m=6.0,
                                                epsilon=float(sol.get("epsilon", 0.05)),
                                                horizon_s=5.0, dt=0.2,
                                                samples_per_mode=1, max_cells=9)
                except Exception as exc:  # noqa: BLE001
                    field = {"status": "error", "reason": repr(exc)}
                ds_rows.append({"recording": int(rid), "frame": ctx.frame,
                                "phase": r.phase, "p_hit0": round(r.p_hit0, 4),
                                "a_c": round(r.a_c, 4), "a_e": round(r.a_e, 4),
                                "n_pred": len(preds), "lrp": lrp,
                                "field_status": (field or {}).get("status") if field else None,
                                "field_reason": (field or {}).get("reason") if field else None})
        rows[ds] = {"status": "ok", "n": len(ds_rows), "frames": ds_rows}
        print(ds, "n", len(ds_rows), "phases",
              [x.get("phase") for x in ds_rows], flush=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
