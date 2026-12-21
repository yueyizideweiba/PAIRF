#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""评测一个已有多模态 checkpoint（不改权重）。

用途：train_multimodal.py 的训练产物可能带有历史截断参数；这里统一用
`min_mode_prob=0` 评测全部 K 条模态，避免“显示截断丢掉最好模态”把 ADE 抬高。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

import avf_config as C  # noqa: E402
from experiments.prediction import training_data as TD  # noqa: E402
from experiments.prediction.baselines import predict_baseline  # noqa: E402
from experiments.prediction.metrics import evaluate, min_ade_fde  # noqa: E402
from experiments.prediction.model import ModelSpec, build_model  # noqa: E402
from experiments.prediction.runner import batches_for_samples  # noqa: E402


def _rows_for_split(ckpt, dataset, recs, samples, stride, history, horizon, dt, split,
                    safety_cv=False):
    from experiments import dataset_registry as REG
    cfg = C.load_config()
    d_node = int(ckpt["state_dict"]["node_in.0.weight"].shape[1])
    model = build_model(ModelSpec(
        d_node=d_node,
        d=int(ckpt["signature"]["d"]),
        k_modes=int(ckpt["signature"]["k_modes"]),
        future_len=int(ckpt["signature"]["future_len"])))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    pairs = []
    for rid in recs:
        wins = TD.windows_for_recording(dataset, int(rid), config=cfg,
                                        n_samples=int(samples), stride=int(stride),
                                        history_frames=int(history), horizon_s=float(horizon))
        for w in wins:
            s = TD.sample_from_window(w, dt_pred=float(dt), max_hist=int(history),
                                      horizon_s=float(horizon),
                                      include_context=(int(d_node) > 14))
            if s is not None:
                pairs.append((w, s))
    rows = batches_for_samples(model, [s for _, s in pairs], float(horizon), float(dt),
                               min_mode_prob=0.0, checkpoint_id=os.path.basename(
                                   str(ckpt.get("_path", ""))), safety_cv=bool(safety_cv))
    # baselines on exactly the same windows
    bl = {}
    for name in ("cv_baseline", "ca_baseline"):
        brows = []
        for w, s in pairs:
            try:
                b = predict_baseline(w.online_context(), model_type=name,
                                     horizon_s=float(horizon), dt=float(dt))
                d = b.to_dict()
                d["gt_xy"] = np.asarray(s.gt_xy, dtype=np.float64).tolist()
                brows.append(d)
            except Exception:  # noqa: BLE001
                continue
        bl[name] = evaluate(brows, n_min=20, split=split) if brows else {
            "available": False, "reason": "no_rows", "n": 0}
    return evaluate(rows, n_min=20, split=split), bl, len(pairs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--stride", type=int, default=200)
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--safety-cv", action="store_true",
                    help="加入确定性 CV 保底模态；指标是 hybrid，不是纯 GNN")
    args = ap.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    meta = ck.get("meta") or {}
    split = meta.get("split") or {}
    dataset = args.dataset or meta.get("dataset")
    if not dataset or not split:
        print("checkpoint 缺少 dataset/split 元数据", file=sys.stderr)
        return 2
    test, bl, n = _rows_for_split(ck, dataset, split.get("test") or [],
                                  args.samples, args.stride, args.history,
                                  args.horizon, args.dt, "test",
                                  safety_cv=bool(args.safety_cv))
    out = {"checkpoint": args.checkpoint, "dataset": dataset, "split": split,
           "n_pairs": n, "test": test, "baselines": bl,
           "note": "评测使用全部 K 条模态（min_mode_prob=0），不把截断后的指标当模型能力"}
    path = args.out or os.path.join(os.path.dirname(args.checkpoint), "metrics_eval.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("test n=%s ADE=%s FDE=%s" % (test.get("n"), test.get("min_ade_m"),
                                       test.get("min_fde_m")))
    for k, b in bl.items():
        print("%-11s ADE=%s FDE=%s" % (k, b.get("min_ade_m"), b.get("min_fde_m")))
    print("写入", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
