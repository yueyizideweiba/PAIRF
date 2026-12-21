#!/usr/bin/env python
"""导出汇报页用的 QTP 案例（rounD 04 · 帧 22174 · 指定目标车）。

把窗口历史、实测后续、六模态（含逐位置协方差）与模态外质量写成 JSON，
供 `plot_qtp_slide.py` 直接读，出图时不再需要 torch。

用法：
    python tools/export_qtp_case.py --target 523
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="rounD")
    ap.add_argument("--recording", type=int, default=4)
    ap.add_argument("--frame", type=int, default=22174)
    ap.add_argument("--target", type=int, default=523)
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--checkpoint", default="runs/models/qtp.pt")
    ap.add_argument("--out", default="runs/paper/slide_qtp_case.json")
    a = ap.parse_args()

    from experiments.prediction.predictor_qtp import PredictorQTP

    cfg = C.load_config()
    dd = REG.resolve_data_dir(a.dataset, cfg)
    rec = LA.read_recording(a.dataset, dd, a.recording)
    f = int(a.frame)
    cands = [int(t) for t, tr in rec["tracks"].items()
             if all(x in tr for x in (f, f + 75))]
    if a.target not in cands:
        raise SystemExit("目标车 %d 在帧 %d 的候选里没有：%s" % (a.target, f, cands))
    win = LA.build_window(a.dataset, a.recording, f, cands[0],
                          history_frames=a.history, future_frames=75,
                          data_dir=dd, config=cfg, require_future=True)
    qtp = PredictorQTP(a.checkpoint, horizon_s=3.0, dt=0.2,
                       max_hist=a.history)
    qtp.warmup() if hasattr(qtp, "warmup") else None
    batch = qtp.predict(dataclasses.replace(win.online_context(), ego_id=a.target))

    ego_hist = [list(win.history[a.target][k].position)
                for k in sorted(win.history[a.target])]
    gt = win.future_ground_truth.get(a.target, {})
    ego_future = [list(gt[k].position) for k in sorted(gt)]

    neighbors = {}
    for tid, frames in win.history.items():
        st = frames.get(f)
        if st is None or int(tid) == a.target:
            continue
        neighbors[str(tid)] = {"pos": list(st.position), "yaw": float(st.yaw),
                               "l": float(st.dimensions[2]), "w": float(st.dimensions[0]),
                               "cls": st.cls}
    st0 = win.history[a.target][f]
    payload = {
        "schema": "qtp-slide-case/1.0.0",
        "dataset": a.dataset, "recording": a.recording, "frame": f,
        "target": a.target, "target_state": {
            "pos": list(st0.position), "yaw": float(st0.yaw),
            "vel": [float(st0.velocity[0]), float(st0.velocity[1])],
            "v": float(np.hypot(*st0.velocity)),
            "l": float(st0.dimensions[2]), "w": float(st0.dimensions[0])},
        "history": ego_hist, "future": ego_future, "neighbors": neighbors,
        "p_unknown": float(batch.p_unknown),
        "modes": [{"mode_id": int(m.mode_id), "prob": float(m.prob),
                   "sigma_m": float(m.sigma_m),
                   "xy": [[float(x), float(y)] for x, y in m.xy],
                   "cov": m.meta["cov_profile"]["cov"]} for m in batch.modes],
    }
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False), "utf8")
    print("saved", out)
    print("p_unknown=%.4f" % batch.p_unknown,
          "probs=", [round(m.prob, 3) for m in batch.modes])


if __name__ == "__main__":
    main()
