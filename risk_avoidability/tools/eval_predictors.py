#!/usr/bin/env python
"""同窗口预测器对照：QTP vs CV vs CA。

同窗口 = 同一组 (recording, frame, agent)，三个方法吃完全一样的输入，
避免"各自挑窗口"带来的不可比。
"""
from __future__ import annotations

import argparse, dataclasses, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402
from experiments.prediction.baselines import predict_baseline  # noqa: E402

HORIZON, DT = 3.0, 0.2


def metrics(batch, truth):
    mu = np.asarray([m.xy[:len(truth)] for m in batch.modes], dtype=np.float64)
    p = np.asarray([m.prob for m in batch.modes], dtype=np.float64)
    d = np.linalg.norm(mu - truth[None, :, :], axis=2)       # [K,T]
    k = int(np.argmin(d.mean(axis=1)))
    return {"minADE": float(d[k].mean()), "minFDE": float(d[k, -1]),
            "ADE_top1": float(d[int(np.argmax(p))].mean()),
            "FDE_top1": float(d[int(np.argmax(p)), -1]),
            "miss": float(d[:, -1].min() > 2.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["inD", "rounD", "highD", "exiD"])
    ap.add_argument("--recordings", nargs="+", type=int, default=[6, 7])
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--checkpoint", default="runs/models/qtp.pt")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from experiments.prediction.predictor_qtp import PredictorQTP
    qtp = PredictorQTP(a.checkpoint, horizon_s=HORIZON, dt=DT, max_hist=a.history)
    cfg = C.load_config()
    rows = {}
    n_steps = int(round(HORIZON / DT))
    for ds in a.datasets:
        dd = REG.resolve_data_dir(ds, cfg)
        acc = {m: [] for m in ("QTP", "CV", "CA")}
        for rid in [r + (1 if ds == "highD" else 0) for r in a.recordings]:
            try:
                rec = LA.read_recording(ds, dd, rid)
            except Exception:
                continue
            fps = float(rec.get("fps") or 25.0)
            fut = int(round(HORIZON * fps))
            step = max(1, int(round(DT * fps)))
            for f in range(a.start, a.start + a.frames * a.stride, a.stride):
                cands = [int(t) for t, tr in rec["tracks"].items()
                         if all(x in tr for x in (f, f + fut))]
                if not cands:
                    continue
                try:
                    win = LA.build_window(ds, rid, f, cands[0], history_frames=a.history,
                                          future_frames=fut, data_dir=dd, config=cfg,
                                          require_future=True)
                except Exception:
                    continue
                ctx = win.online_context()
                for tid in cands[:6]:
                    gt = win.future_ground_truth.get(int(tid)) or {}
                    truth = []
                    for i in range(1, n_steps + 1):
                        st = gt.get(f + i * step)
                        if st is None:
                            break
                        truth.append([float(st.position[0]), float(st.position[1])])
                    if len(truth) < n_steps:
                        continue
                    truth = np.asarray(truth)
                    c2 = dataclasses.replace(ctx, ego_id=int(tid))
                    try:
                        bs = {"QTP": qtp.predict(c2),
                              "CV": predict_baseline(c2, model_type="cv_baseline",
                                                     horizon_s=HORIZON, dt=DT),
                              "CA": predict_baseline(c2, model_type="ca_baseline",
                                                     horizon_s=HORIZON, dt=DT)}
                    except Exception:
                        continue
                    for k, b in bs.items():
                        acc[k].append(metrics(b, truth))
        rows[ds] = {k: {kk: float(np.mean([x[kk] for x in v])) for kk in
                        ("minADE", "minFDE", "ADE_top1", "FDE_top1", "miss")}
                    for k, v in acc.items() if v}
        rows[ds]["_n"] = len(acc["QTP"])
        print("%s n=%d" % (ds, len(acc["QTP"])))

    print("\n同窗口对照（留出 recordings=%s，3 s 预测，单位 m）" % a.recordings)
    print("%-7s %-6s %9s %9s %9s %9s %8s" %
          ("数据集", "方法", "minADE", "minFDE", "ADE@top1", "FDE@top1", "MissRate"))
    print("-" * 70)
    for ds, blk in rows.items():
        for m in ("QTP", "CV", "CA"):
            if m not in blk:
                continue
            v = blk[m]
            print("%-7s %-6s %9.3f %9.3f %9.3f %9.3f %8.3f"
                  % (ds if m == "QTP" else "", m, v["minADE"], v["minFDE"],
                     v["ADE_top1"], v["FDE_top1"], v["miss"]))
    ok = [ds for ds, b in rows.items() if "QTP" in b and "CV" in b]
    if ok:
        g = np.mean([100 * (1 - rows[d]["QTP"]["minADE"] / rows[d]["CV"]["minADE"])
                     for d in ok])
        g2 = np.mean([100 * (1 - rows[d]["QTP"]["minFDE"] / rows[d]["CV"]["minFDE"])
                      for d in ok])
        print("\nQTP 相对 CV 平均提升：minADE %.1f%%, minFDE %.1f%%" % (g, g2))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("写出", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
