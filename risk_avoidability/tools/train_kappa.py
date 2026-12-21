#!/usr/bin/env python
"""Train KG edge reliability κ: P(edge becomes a real conflict in horizon).

Offline label: pair's future minimum center distance ≤ 3 m. Online features:
relation, distance, closing speed, a_req. κ is used as edge reliability, not as
a free correction gain.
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
from experiments.kg_correction.temporal_kg import build_snapshot  # noqa: E402

REL = ("front", "rear", "left", "right", "other")
FEATURES = ["dist_norm", "closing_norm", "a_req_norm"] + ["rel_" + r for r in REL]


def feats(e, nodes):
    na, nb = nodes.get(e["a"], {}), nodes.get(e["b"], {})
    va = na.get("vel") or [0.0, 0.0]
    vb = nb.get("vel") or [0.0, 0.0]
    dx = (nb.get("pos") or [0, 0])[0] - (na.get("pos") or [0, 0])[0]
    dz = (nb.get("pos") or [0, 0])[1] - (na.get("pos") or [0, 0])[1]
    d = max(1e-6, math.hypot(dx, dz))
    closing = max(0.0, ((va[0] - vb[0]) * dx + (va[1] - vb[1]) * dz) / d)
    rel = e.get("relation") or "other"
    onehot = [1.0 if rel == r else 0.0 for r in REL]
    return [min(2.0, d / 40.0), min(2.0, closing / 20.0),
            min(2.0, float(e.get("a_req") or 0.0) / 5.0)] + onehot


def collect(datasets, per_ds, cfg):
    X, y, groups = [], [], []
    for ds in datasets:
        for rid in REG.list_recordings(ds, config=cfg)[:per_ds]:
            try:
                wins = TD.windows_for_recording(ds, int(rid), config=cfg, n_samples=2,
                                                stride=500, history_frames=20,
                                                horizon_s=3.0)
            except Exception:  # noqa: BLE001
                continue
            for w in wins:
                ctx = w.online_context()
                snap = build_snapshot(w)
                f = int(ctx.frame)
                fut = w.future_ground_truth
                for e in snap["edges"].values():
                    a, b = e["a"], e["b"]
                    pos = False
                    for fa in (fut.get(int(a)) or {}):
                        sa = fut[int(a)][fa]
                        for fb in (fut.get(int(b)) or {}):
                            sb = fut[int(b)][fb]
                            if abs(int(fa) - int(fb)) <= 2:
                                if math.hypot(sa.position[0] - sb.position[0],
                                              sa.position[1] - sb.position[1]) <= 3.0:
                                    pos = True
                                    break
                        if pos:
                            break
                    X.append(feats(e, snap["nodes"])); y.append(1 if pos else 0)
                    groups.append("%s/%d" % (ds, rid))
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64), groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="inD,rounD,highD")
    ap.add_argument("--per-dataset", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(
        ROOT, "pretrained", "kg_kappa_model.npz"))
    args = ap.parse_args()
    X, y, groups = collect([x for x in args.datasets.split(",") if x], args.per_dataset,
                           C.load_config())
    print("edges", len(X), "pos", int(y.sum()) if len(y) else 0,
          "rate", round(float(y.mean()) if len(y) else 0, 4))
    if len(X) < 30 or len(set(y.tolist())) < 2:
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
    meta = {"features": FEATURES, "auc": auc, "acc": acc, "n_train": int(tr.sum()),
            "n_test": int(te.sum()), "label": "future_pair_distance_le_3m",
            "note": "kappa=edge reliability, not free correction gain"}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, mean=mean, std=std, coef=clf.coef_[0],
             intercept=clf.intercept_[0], meta=json.dumps(meta, ensure_ascii=False))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
