#!/usr/bin/env python
"""Train hidden-lane occupancy prior for π_lane ghosts.

Positive: a lane cell has no visible participant now, but a track that is not
visible now appears there in the future horizon. Negative: no such reveal.
Features are online: geometry, visibility/occlusion, nearby traffic.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from experiments.prediction import training_data as TD  # noqa: E402
from experiments.lane_prior import OCC_FEATURES, occupancy_feature_vector  # noqa: E402
from experiments.occlusion_geometry import _blocked  # noqa: E402


def collect(datasets, per_ds, cfg):
    X, y, groups = [], [], []
    for ds in datasets:
        ddir = REG.resolve_data_dir(ds, cfg)
        for rid in REG.list_recordings(ds, config=cfg)[:per_ds]:
            try:
                wins = TD.windows_for_recording(ds, int(rid), config=cfg, n_samples=2,
                                                stride=500, history_frames=20,
                                                horizon_s=3.0)
            except Exception:  # noqa: BLE001
                continue
            for w in wins:
                ctx = w.online_context()
                ego = ctx.tracks[int(ctx.ego_id)][int(ctx.frame)]
                cur = int(ctx.frame)
                future = w.future_ground_truth
                others = [(int(t), tr[cur]) for t, tr in ctx.tracks.items()
                          if int(t) != int(ctx.ego_id) and tr.get(cur) is not None]
                hidden = []
                for tid, tr in future.items():
                    if int(tid) == int(ctx.ego_id):
                        continue
                    fs = sorted(tr)
                    if fs:
                        hidden.append((int(tid), fs[0], tr[fs[0]].position))
                if not hidden:
                    continue
                n_near = len(others)
                for lane in (ctx.map.lanes or [])[:24]:
                    cl = np.asarray(lane.get("centerline") or [], dtype=np.float64)
                    if len(cl) < 2:
                        continue
                    length = float(np.sum(np.linalg.norm(np.diff(cl, axis=0), axis=1)))
                    step = max(1, len(cl) // 8)
                    for i in range(0, len(cl), step):
                        p = cl[i]
                        d = math.hypot(p[0] - ego.position[0], p[1] - ego.position[1])
                        if d < 6.0 or d > 60.0:
                            continue
                        j = min(len(cl) - 1, i + 1)
                        lane_yaw = math.atan2(cl[j][1] - cl[i][1],
                                              cl[j][0] - cl[i][0])
                        bearing = math.atan2(p[0] - ego.position[0],
                                             p[1] - ego.position[1])
                        occ = _blocked((ego.position[0], ego.position[1]),
                                       (p[0], p[1]), others)
                        nearest = min((math.hypot(st.position[0] - p[0],
                                                  st.position[1] - p[1])
                                       for _, st in others), default=60.0)
                        fv = occupancy_feature_vector(
                            d, bearing, lane_yaw, float(ego.yaw),
                            float(lane.get("width_m") or 3.5),
                            math.hypot(*ego.velocity), n_near,
                            occ is not None, nearest, length)
                        pos = any(math.hypot(hp[0] - p[0], hp[1] - p[1]) <= 2.0
                                  for _, _, hp in hidden)
                        X.append(fv); y.append(1 if pos else 0)
                        groups.append("%s/%d" % (ds, rid))
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64), groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="inD,rounD,highD")
    ap.add_argument("--per-dataset", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(ROOT, "pretrained", "lane_occupancy_model.npz"))
    args = ap.parse_args()
    cfg = C.load_config()
    X, y, groups = collect([x for x in args.datasets.split(",") if x], args.per_dataset, cfg)
    print("samples", len(X), "pos", int(y.sum()) if len(y) else 0,
          "rate", round(float(y.mean()) if len(y) else 0, 4))
    if len(X) < 30:
        return 1
    groups = np.asarray(groups); recs = sorted(set(groups.tolist()))
    train_rec = set(recs[:max(1, int(len(recs) * 0.7))])
    tr = np.array([g in train_rec for g in groups]); te = ~tr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, accuracy_score
    mean = X[tr].mean(0); std = X[tr].std(0); std[std < 1e-9] = 1.0
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit((X[tr] - mean) / std, y[tr])
    p = clf.predict_proba((X[te] - mean) / std)[:, 1]
    auc = float(roc_auc_score(y[te], p)) if len(set(y[te])) > 1 else float("nan")
    acc = float(accuracy_score(y[te], (p >= 0.5).astype(int)))
    print("train", int(tr.sum()), "test", int(te.sum()), "AUC", round(auc, 4),
          "acc", round(acc, 4))
    meta = {"features": list(OCC_FEATURES), "n_train": int(tr.sum()),
            "n_test": int(te.sum()), "auc": auc, "acc": acc,
            "rate": float(y.mean()), "datasets": args.datasets,
            "label": "unoccupied_now_and_entered_in_future_lane"}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, mean=mean, std=std, coef=clf.coef_[0],
             intercept=clf.intercept_[0], meta=json.dumps(meta, ensure_ascii=False))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
