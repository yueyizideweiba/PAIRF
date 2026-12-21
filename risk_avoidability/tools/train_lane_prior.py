#!/usr/bin/env python
"""Train the learned π_lane prior on LevelX maps and future lane occupancy."""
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
from experiments.lane_prior import FEATURES, feature_vector  # noqa: E402


def _features_for(lane, point, ego, n_near):
    dx, dz = point[0] - ego.position[0], point[1] - ego.position[1]
    dist = math.hypot(dx, dz)
    bearing = math.atan2(dx, dz)
    cl = lane.get("centerline") or []
    idx = cl.index(point) if point in cl else 0
    j = min(len(cl) - 1, idx + 1)
    lane_yaw = math.atan2(cl[j][1] - cl[idx][1], cl[j][0] - cl[idx][0])
    return feature_vector(dist, bearing, lane_yaw, float(ego.yaw),
                          float(lane.get("width_m") or 3.5),
                          math.hypot(*ego.velocity), n_near)


def collect(datasets, per_ds, cfg):
    X, y, groups = [], [], []
    for ds in datasets:
        ddir = REG.resolve_data_dir(ds, cfg)
        recs = REG.list_recordings(ds, config=cfg)[:per_ds]
        for rid in recs:
            try:
                wins = TD.windows_for_recording(ds, int(rid), config=cfg, n_samples=2,
                                                stride=500, history_frames=20,
                                                horizon_s=3.0)
            except Exception as exc:  # noqa: BLE001
                print("skip", ds, rid, repr(exc)[:80]); continue
            for w in wins:
                ctx = w.online_context()
                ego = ctx.tracks[int(ctx.ego_id)][int(ctx.frame)]
                future = w.future_ground_truth
                n_near = sum(1 for t, tr in ctx.tracks.items()
                             if int(t) != int(ctx.ego_id)
                             and (tr.get(int(ctx.frame)) is not None))
                for lane in (ctx.map.lanes or [])[:16]:
                    cl = lane.get("centerline") or []
                    if len(cl) < 2:
                        continue
                    step = max(1, len(cl) // 8)
                    for i in range(0, len(cl), step):
                        p = cl[i]
                        d = math.hypot(p[0] - ego.position[0], p[1] - ego.position[1])
                        if d < 6.0 or d > 60.0:
                            continue
                        # π_lane 的标签：自车未来是否走这条车道（lane-following prior）
                        pos = False
                        for st in (future.get(int(ctx.ego_id)) or {}).values():
                            if math.hypot(st.position[0] - p[0],
                                          st.position[1] - p[1]) <= 2.0:
                                pos = True
                                break
                        X.append(_features_for(lane, p, ego, n_near))
                        y.append(1 if pos else 0)
                        groups.append("%s/%d" % (ds, rid))
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64), groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="inD,rounD,highD")
    ap.add_argument("--per-dataset", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(ROOT, "pretrained", "lane_prior.npz"))
    args = ap.parse_args()
    cfg = C.load_config()
    names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    X, y, groups = collect(names, args.per_dataset, cfg)
    print("samples", len(X), "pos", int(y.sum()),
          "rate", round(float(y.mean()) if len(y) else 0.0, 4))
    if len(X) < 20:
        print("too few samples"); return 1
    groups = np.asarray(groups)
    recs = sorted(set(groups.tolist()))
    split = int(len(recs) * 0.7)
    train_rec = set(recs[:split])
    tr = np.array([g in train_rec for g in groups])
    te = ~tr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, accuracy_score
    mean = X[tr].mean(0); std = X[tr].std(0); std[std < 1e-9] = 1.0
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit((X[tr] - mean) / std, y[tr])
    p = clf.predict_proba((X[te] - mean) / std)[:, 1]
    auc = float(roc_auc_score(y[te], p)) if len(set(y[te])) > 1 else float("nan")
    acc = float(accuracy_score(y[te], (p >= 0.5).astype(int)))
    print("train", int(tr.sum()), "test", int(te.sum()), "AUC", round(auc, 4),
          "acc", round(acc, 4))
    meta = {"features": list(FEATURES), "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "auc": auc, "acc": acc, "rate": float(y.mean()),
            "datasets": names, "split_recordings": {"train": sorted(train_rec),
                                                    "test": sorted(set(recs) - train_rec)}}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, mean=mean, std=std, coef=clf.coef_[0],
             intercept=clf.intercept_[0], meta=json.dumps(meta, ensure_ascii=False))
    print("wrote", args.out)
    return 0 if auc > 0.5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
