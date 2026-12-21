#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 4 冒烟：真实窗口上的空间场 + 时间序列 + 三种 LRP + 残余风险。

产物 `output/migration/stage04/outputs.json`（安全序列化，null 带原因）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(ROOT, "output", "migration", "stage04")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="rounD")
    ap.add_argument("--recording", type=int, default=0)
    ap.add_argument("--frame", type=int, default=2000)
    ap.add_argument("--ego", type=int, default=342)
    ap.add_argument("--checkpoint", default=os.path.join(
        ROOT, "output", "experiments", "multimodal", "rounD-5s-v6", "model.pt"))
    ap.add_argument("--calibration", default=os.path.join(
        ROOT, "output", "experiments", "multimodal", "rounD-5s-v6", "unknown_calibration.json"))
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--frame_step", type=int, default=4)
    ap.add_argument("--half", type=float, default=9.0)
    ap.add_argument("--res", type=float, default=6.0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import torch
    torch.set_num_threads(4)
    import avf_config as C
    import phase_zones as P
    from experiments import dataset_registry as reg, levelx_adapter as LA
    from experiments.outputs import lrp as LRP, residual as RES, serialize as SER
    from experiments.outputs import spatial as SP, temporal as TP
    from experiments.prediction import calibration as CAL
    from experiments.prediction.predictor import Predictor
    from experiments.solver import action_conditioned_solver as ACS
    from dataclasses import replace as _rep

    cfg = C.load_config()
    rec_dir = reg.resolve_data_dir(args.dataset, cfg)
    rec = LA.read_recording(args.dataset, rec_dir, int(args.recording))
    ego = int(args.ego)
    st = rec["tracks"][ego].get(int(args.frame))
    cand = sorted((__import__("math").hypot(v["x"] - st["x"], v["z"] - st["z"]), t)
                  for t, tr in rec["tracks"].items() if t != ego and (v := tr.get(int(args.frame))))
    part = int(cand[0][1])
    pr = Predictor(checkpoint_path=args.checkpoint, calibration=CAL.load(args.calibration),
                   horizon_s=5.0, dt=0.2, max_hist=12)
    params = dict(P.PHASE_PARAMS_DEFAULT, legacy_mode=False)
    params.update({"t_react": 0.7, "jerk_mps3": 20.0})
    fps = float(rec["fps"])
    fut = int(round(5.0 * fps))

    def window(f, actor):
        return LA.build_window(args.dataset, int(args.recording), int(f), int(actor),
                               history_frames=20, future_frames=fut,
                               data_dir=rec_dir, config=cfg)

    # ---- 空间（当前帧）
    win = window(args.frame, ego)
    ctx = win.online_context()
    preds = {part: pr.predict(_rep(ctx, ego_id=part))}
    spatial = SP.evaluate_spatial(ctx, preds, params, half_m=args.half, res_m=args.res,
                                  epsilon=0.05, horizon_s=5.0, dt=0.2,
                                  samples_per_mode=1, max_cells=9,
                                  visualization={"alpha": 0.5, "min_prob_shown": 0.0})
    # ---- 时间（连续帧）
    results = []
    for k in range(int(args.frames)):
        f = int(args.frame) - (int(args.frames) - 1 - k) * int(args.frame_step)
        try:
            c2 = window(f, ego).online_context()
            b2 = pr.predict(_rep(c2, ego_id=part))
            results.append((f, ACS.solve(c2, {part: b2}, params, horizon_s=5.0, dt=0.2,
                                         epsilon=0.05, samples_per_mode=1, min_samples=2)))
        except Exception as exc:  # noqa: BLE001
            results.append((f, None))
    results = [(f, r) for f, r in results if r is not None]
    temporal = (TP.evaluate_sequence(results, fps=fps, t_react=0.7, epsilon=0.05)
                if results else {"status": "unavailable", "reason": "no_solvable_frame"})
    guard = TP.assess_execution_window(temporal.get("series") or [],
                                       {"abstain": False, "p_unknown": 0.05})
    # ---- 三种 LRP
    fc_prior = None
    gt = None
    try:
        from lrp_forecast import PoseSource, forecast_lrp, gt_lrp
        import levelx as LX

        class _LXSource(PoseSource):
            def __init__(self, scene):
                self.sc = scene
                self.fps = float(scene.fps)

            def keys(self):
                return list(self.sc.track_ids())

            def frames(self):
                return list(range(int(self.sc.num_frames)))

            def pose(self, key, frame):
                import numpy as np
                p = self.sc.get_track_pose(int(key), int(frame))
                return None if p is None else np.asarray(p, dtype=np.float64)

            def dims(self, key):
                return list(self.sc.get_track_dimensions(int(key)))

        src = _LXSource(LX.LevelXScene(rec_dir, recording_id=int(args.recording), fps=fps))
        wide = list(range(max(0, int(args.frame) - 60), min(int(src.sc.num_frames),
                                                           int(args.frame) + 30)))
        fc_prior = forecast_lrp(src, (ego, part), int(args.frame), frames=wide)
        gt = gt_lrp(src, (ego, part), wide)
    except Exception as exc:  # noqa: BLE001
        fc_prior = {"abstain": True, "reason": "forecast_failed: %r" % (exc,)}
        gt = None
    lrp = LRP.assemble(temporal.get("criterion_lrp"), temporal.get("criterion_lrp_status"),
                       temporal.get("criterion_lrp_reason"), fc_prior, gt)
    # ---- 残余风险（用最后可解帧的最佳紧急动作）
    residual = {"status": "unavailable", "reason": "no_solvable_frame"}
    if results:
        last = results[-1][1]
        risk = last.best_ue or last.best_emergency
        if risk is not None:
            try:
                import severity as SV
                dims_e = last and ctx.tracks[ego][ctx.frame].dimensions
                dims_p = ctx.tracks[part][ctx.frame].dimensions
                m_e = float(SV.mass_of(dims_e)) if hasattr(SV, "mass_of") else 1500.0
                m_p = float(SV.mass_of(dims_p)) if hasattr(SV, "mass_of") else 1500.0
            except Exception:  # noqa: BLE001
                m_e = m_p = 1500.0
            rel = float((ctx.tracks[ego][ctx.frame].yaw - ctx.tracks[part][ctx.frame].yaw
                         + 3.141592653589793) % (2 * 3.141592653589793) - 3.141592653589793)
            geo = ("oncoming" if abs(rel) > 2.35 else ("side" if abs(rel) > 0.78 else "front"))
            residual = RES.residual_risk(risk, masses=(m_e, m_p), geometry=geo)
    out = {"spatial": spatial, "temporal": temporal, "execution_window": guard,
           "lrp": lrp, "residual_risk": residual,
           "provenance": {"dataset": args.dataset, "recording_id": int(args.recording),
                          "frame": int(args.frame), "ego": ego, "participant": part,
                          "checkpoint": os.path.basename(args.checkpoint)}}
    data, nulls = SER.sanitize(out, default_reason="unavailable_in_window")
    data["nulls"] = nulls
    with open(os.path.join(OUT, "outputs.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, allow_nan=False)
    sp = data["spatial"]
    print("空间：status=%s cells=%s eps=%s 危险包络=%s"
          % (sp.get("status"), sp.get("cells"), sp.get("epsilon"),
             (sp.get("danger_envelope") or {}).get("valid")))
    tp = data["temporal"]
    print("时间：status=%s 首预警=%s 首发生=%s WCS=%s TAI=%s criterion_lrp=%s(%s)"
          % (tp.get("status"), (tp.get("boundaries") or {}).get("first_warning"),
             (tp.get("boundaries") or {}).get("first_occurrence"),
             tp.get("wcs"), tp.get("tai"), tp.get("criterion_lrp"),
             tp.get("criterion_lrp_status")))
    print("LRP：forecast=%s｜gt=%s" % (data["lrp"]["lrp_forecast"]["status"],
                                      data["lrp"]["gt_lrp"]["status"]))
    print("残余风险：%s R=%s" % (data["residual_risk"].get("status"),
                              data["residual_risk"].get("R")))
    print("nulls=%d｜写入 %s" % (len(nulls), OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
