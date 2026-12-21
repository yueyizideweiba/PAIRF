#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 2 冒烟：真实窗口上的一次推理形状/耗时/守恒 + 基线与幽灵预算。

产物 `output/migration/stage02/smoke.json`。若没有 checkpoint，`gnn_multimodal`
标记为 unavailable（不伪造结果），基线仍可跑（标注 baseline）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(ROOT, "output", "migration", "stage02")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="inD")
    ap.add_argument("--recording", type=int, default=0)
    ap.add_argument("--frame", type=int, default=2000)
    ap.add_argument("--ego", type=int, default=None)
    ap.add_argument("--checkpoint", default=os.path.join(
        ROOT, "output", "experiments", "multimodal", "inD-smoke", "model.pt"))
    ap.add_argument("--calibration", default=os.path.join(
        ROOT, "output", "experiments", "multimodal", "inD-smoke", "unknown_calibration.json"))
    ap.add_argument("--horizon", type=float, default=3.0)
    ap.add_argument("--dt", type=float, default=0.2)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import numpy as np
    import torch
    torch.set_num_threads(4)     # 96 核上默认线程数会让小图前向竞争
    import avf_config as C
    from experiments import dataset_registry as reg
    from experiments import levelx_adapter as LA
    from experiments.prediction import calibration as CAL
    from experiments.prediction import ghosts as GH
    from experiments.scene_contract import OcclusionSpec
    from experiments.prediction.baselines import predict_baseline
    from experiments.prediction.predictor import (GraphError, ModelUnavailable,
                                                   Predictor)

    cfg = C.load_config()
    rec_dir = reg.resolve_data_dir(args.dataset, cfg)
    rec = LA.read_recording(args.dataset, rec_dir, int(args.recording))
    ego = int(args.ego) if args.ego is not None else max(rec["tracks"],
                                                         key=lambda t: len(rec["tracks"][t]))
    win = LA.build_window(args.dataset, int(args.recording), current_frame=int(args.frame),
                          ego_id=ego, history_frames=20,
                          future_frames=int(round(args.horizon * rec["fps"])),
                          data_dir=rec_dir, config=cfg)
    ctx = win.online_context()
    out = {"dataset": args.dataset, "recording_id": int(args.recording),
           "ego_id": ego, "frame": int(args.frame), "fps": rec["fps"],
           "window": {k: v for k, v in win.summary().items()
                      if k in ("tracks", "history_frames", "future_frames", "map_status")}}
    # 1) 哨兵：完整 SceneWindow 不能进 predict
    try:
        from experiments.prediction import graph_builder as GB
        GB.build_graph(win)
        out["sentinel"] = {"ok": False, "note": "居然接受了带 future 的窗口"}
    except GraphError as exc:
        out["sentinel"] = {"ok": True, "code": str(exc)[:80]}

    # 2) gnn_multimodal
    cal = CAL.load(args.calibration)
    # 若 checkpoint 有 meta，以其 horizon/dt 为准（避免与训练不一致）
    try:
        import torch
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        pre = (payload.get("meta") or {}).get("preprocess") or {}
        if pre.get("horizon_s"):
            args.horizon = float(pre["horizon_s"])
        if pre.get("dt_pred"):
            args.dt = float(pre["dt_pred"])
    except Exception:  # noqa: BLE001
        pass
    try:
        pred = Predictor(checkpoint_path=args.checkpoint, calibration=cal,
                         horizon_s=args.horizon, dt=args.dt, max_hist=12)
        from experiments.prediction import graph_builder as _GB
        tg = []
        for _ in range(3):
            t0 = time.time(); _GB.build_graph(ctx, max_nodes=16, max_hist=12)
            tg.append((time.time() - t0) * 1e3)
        out["graph_build_ms_median"] = round(float(np.median(tg)), 2)
        pred.predict(ctx)                     # warmup（首次含图构建/torch 初始化）
        times = []
        for _ in range(3):
            t0 = time.time()
            b = pred.predict(ctx)
            times.append((time.time() - t0) * 1e3)
        dt_ms = float(np.median(times))
        d = b.to_dict()
        out["gnn_multimodal"] = {
            "available": True, "checkpoint_id": d["checkpoint_id"],
            "calibration_id": d["calibration_id"], "k": d["k"],
            "n_points_per_mode": len(d["modes"][0]["xy"]) if d["modes"] else 0,
            "latency_ms": round(dt_ms, 2), "p_unknown": d["p_unknown"],
            "truncated_mass": d["truncated_mass"],
            "mass": b.check(), "modes_distinct": (
                None if len(d["modes"]) < 2 else
                float(min(max(abs(a["xy"][-1][0] - c["xy"][-1][0]),
                              abs(a["xy"][-1][1] - c["xy"][-1][1]))
                          for i, a in enumerate(d["modes"]) for c in d["modes"][i + 1:]))),
            "warnings": d["warnings"][:3]}
    except ModelUnavailable as exc:
        out["gnn_multimodal"] = {"available": False, "reason": exc.reason}
    except Exception as exc:  # noqa: BLE001
        out["gnn_multimodal"] = {"available": False, "reason": "推理失败：%r" % (exc,)}

    # 3) 基线（显式标注）
    for name in ("cv_baseline", "ca_baseline"):
        d = predict_baseline(ctx, model_type=name, horizon_s=args.horizon, dt=args.dt).to_dict()
        out[name] = {"available": True, "k": d["k"],
                     "n_points_per_mode": len(d["modes"][0]["xy"]),
                     "mass": round(sum(m["prob"] for m in d["modes"]) + d["p_unknown"], 9),
                     "labeled_baseline": d["model_type"] == name,
                     "warnings": d["warnings"][:1]}

    # 4) 幽灵预算（不重复计数）
    # 显式几何遮挡：一个来源、两个方位假设（语义清晰，不依赖"猜哪条轨迹被遮"）
    spec = OcclusionSpec(status="explicit",
                         geometry=[{"source_id": "occ-demo", "occluder_id": "occ-demo",
                                    "bearing_deg": 5.0, "distance_m": 20.0,
                                    "n_hypotheses": 2, "t_occluded_s": 1.5,
                                    "class": "vehicle"}])
    gs = GH.generate(ctx, spec, horizon_s=args.horizon, dt=args.dt)
    out["ghosts"] = {"n_hypotheses": len(gs.hypotheses),
                     "n_sources": len(gs.source_mass),
                     "total_mass": round(gs.total_mass, 6),
                     "calibrated_any": bool(any(h.calibrated for h in gs.hypotheses)),
                     "source_ids": sorted(gs.source_mass)[:3]}
    if out.get("gnn_multimodal", {}).get("available"):
        pu = out["gnn_multimodal"]["p_unknown"]
        out["ghosts"]["fits_unknown_budget"] = bool(gs.total_mass <= pu + 1e-9)
        out["ghosts"]["would_scale"] = bool(gs.total_mass > pu + 1e-9)
        try:
            b2 = pred.predict(ctx, ghost_set=gs)
            d2 = b2.to_dict()
            out["gnn_multimodal_with_ghosts"] = {
                "available": True, "p_unknown": d2["p_unknown"],
                "ghost_total_mass": (d2.get("ghosts") or {}).get("total_mass"),
                "ghost_residual_unknown": (d2.get("ghosts") or {}).get("residual_unknown"),
                "ghost_scaled": (d2.get("ghosts") or {}).get("scaled"),
                "mass": b2.check()}
        except Exception as exc:  # noqa: BLE001
            out["gnn_multimodal_with_ghosts"] = {"available": False, "reason": repr(exc)}
    with open(os.path.join(OUT, "smoke.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    g = out.get("gnn_multimodal", {})
    print("窗口：rec=%s ego=%s frame=%s tracks=%s" % (args.recording, ego, args.frame,
                                                     win.summary()["tracks"]))
    print("gnn_multimodal：%s" % ({"k": g.get("k"), "points": g.get("n_points_per_mode"),
                                   "latency_ms": g.get("latency_ms"),
                                   "p_unknown": g.get("p_unknown")}
                                  if g.get("available") else g.get("reason")))
    print("baselines：cv k=%s，ca k=%s" % (out["cv_baseline"]["k"], out["ca_baseline"]["k"]))
    print("ghosts：%s" % out["ghosts"])
    print("写入 %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
