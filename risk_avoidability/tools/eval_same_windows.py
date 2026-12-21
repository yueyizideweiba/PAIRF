#!/usr/bin/env python
"""同一批窗口上比较 v8 / CV / CA（补上"没有同窗口基线"的证据缺口）。

用与 `tools/train_v8.py` 完全一样的 split / 窗口 / 重采样（5 s @ 0.2 s），
对每个数据集输出 `metrics.json` 里同口径的 minADE/minFDE，并额外给出
同窗口的 CV/CA 数字，写进 `<out>/same-window-baselines.json`。

用法：
    python tools/eval_same_windows.py --dataset inD \
        --checkpoint output/experiments/multimodal/inD-v8/model.pt \
        --out output/experiments/multimodal/inD-v8
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from experiments.prediction import training_data as TD  # noqa: E402
from experiments.prediction.baselines import predict_baseline  # noqa: E402
from experiments.prediction.predictor_v8 import PredictorV8  # noqa: E402

DT = 0.2
HZ = 5.0
TF = int(round(HZ / DT))


def _split(dataset, cfg, n_rec):
    """与 train_v8 完全一致的 split（否则不是同窗口比较）。"""
    recs = REG.list_recordings(dataset, config=cfg)[:max(3, int(n_rec))]
    vals = [r for i, r in enumerate(recs) if i % 5 == 0]
    test = [r for i, r in enumerate(recs) if i % 7 == 0 and r not in vals]
    train = [r for r in recs if r not in vals and r not in test]
    return {"train": train[:max(3, int(len(train) * 0.8))],
            "val": vals, "test": test or vals[:1]}


def _gt(win):
    from experiments.prediction.training_data import resample_polyline
    st = win.future_ground_truth.get(int(win.ego_id)) or {}
    if not st:
        return None
    frames = sorted(st)
    t0 = float(win.end_frame) / float(win.fps)
    times = [float(st[f].timestamp) - t0 for f in frames]
    xy = np.asarray([st[f].position for f in frames], dtype=np.float64)
    if not times or times[-1] < HZ - 1e-6:
        return None
    return resample_polyline(xy, times, DT, HZ)


def _score(batch, gt):
    err = np.asarray([np.linalg.norm(np.asarray(m.xy, dtype=np.float64) - gt, axis=-1)
                      for m in batch.modes])            # [K,T]
    ade = err.mean(-1)
    fde = err[:, -1]
    return float(ade.min()), float(fde.min())


def evaluate(dataset, checkpoint, calibration=None, n_rec=33, samples=8, stride=300,
             history=12):
    cfg = C.load_config()
    split = _split(dataset, cfg, n_rec)
    pred = PredictorV8(checkpoint_path=checkpoint, horizon_s=HZ, dt=DT,
                       max_hist=history, calibration=calibration)
    rows = {"v8": [], "cv": [], "ca": []}
    pu = []
    n_win = 0
    for rid in split["test"]:
        try:
            wins = TD.windows_for_recording(dataset, int(rid), config=cfg,
                                            n_samples=samples, stride=stride,
                                            history_frames=history, horizon_s=HZ)
        except Exception as exc:  # noqa: BLE001
            print("skip", dataset, rid, repr(exc)[:80])
            continue
        for win in wins:
            gt = _gt(win)
            if gt is None:
                continue
            ctx = win.online_context()
            n_win += 1
            try:
                b = pred.predict(ctx)
                a, f = _score(b, gt)
                rows["v8"].append((a, f))
                pu.append(float(b.p_unknown))
            except Exception as exc:  # noqa: BLE001
                print("v8 fail", dataset, rid, win.end_frame, repr(exc)[:80])
            for name, kind in (("cv", "cv_baseline"), ("ca", "ca_baseline")):
                try:
                    bb = predict_baseline(ctx, model_type=kind, horizon_s=HZ, dt=DT)
                    rows[name].append(_score(bb, gt))
                except Exception as exc:  # noqa: BLE001
                    print(name, "fail", repr(exc)[:60])
    out = {"dataset": dataset, "checkpoint": checkpoint,
           "split": split, "n_windows": n_win, "horizon_s": HZ, "dt": DT,
           "note": "同一批测试窗口；指标为 min-over-modes ADE/FDE（与训练 eval 同口径）"}
    for k, v in rows.items():
        if not v:
            out[k] = {"available": False, "n": 0}
            continue
        a = np.asarray(v)
        out[k] = {"available": True, "n": int(len(v)),
                  "min_ade_m": round(float(a[:, 0].mean()), 4),
                  "min_fde_m": round(float(a[:, 1].mean()), 4),
                  "miss_rate": round(float((a[:, 1] > 2.0).mean()), 4)}
    if pu:
        out["v8"]["p_unknown_mean"] = round(float(np.mean(pu)), 4)
    if out["v8"].get("available") and out["cv"].get("available"):
        out["v8_vs_cv"] = {"d_ade": round(out["v8"]["min_ade_m"] - out["cv"]["min_ade_m"], 4),
                           "d_fde": round(out["v8"]["min_fde_m"] - out["cv"]["min_fde_m"], 4),
                           "beats": bool(out["v8"]["min_ade_m"] < out["cv"]["min_ade_m"])}
    if out["v8"].get("available") and out["ca"].get("available"):
        out["v8_vs_ca"] = {"d_ade": round(out["v8"]["min_ade_m"] - out["ca"]["min_ade_m"], 4),
                           "d_fde": round(out["v8"]["min_fde_m"] - out["ca"]["min_fde_m"], 4),
                           "beats": bool(out["v8"]["min_ade_m"] < out["ca"]["min_ade_m"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--recordings", type=int, default=33)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--stride", type=int, default=300)
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cal = None
    if args.calibration and os.path.isfile(args.calibration):
        from experiments.prediction import calibration as CAL
        cal = CAL.load(args.calibration)
    res = evaluate(args.dataset, args.checkpoint, cal, args.recordings,
                   args.samples, args.stride, args.history)
    os.makedirs(args.out, exist_ok=True)
    p = os.path.join(args.out, "same-window-baselines.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
