#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 3 冒烟：真实窗口上的动作条件求解（含诊断与质量标记）。

流程：
  1. 用 Stage 1 适配器建窗口（ego + 一个最近参与者）；
  2. 用 Stage 2 的多模态预测器分别预测两个参与者的未来（每个参与者一次）；
  3. 把**参与者**的 K 条模态作为轨迹假设，固定 ego 动作集求解；
  4. 输出相态、A_c/A_e、p_hit0、动作数/样本数/耗时、约束利用率、逐参与者诊断。

产物 `output/migration/stage03/solve.json`；无 checkpoint 时预测部分标 unavailable。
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

OUT = os.path.join(ROOT, "output", "migration", "stage03")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="rounD")
    ap.add_argument("--recording", type=int, default=0)
    ap.add_argument("--frame", type=int, default=2000)
    ap.add_argument("--ego", type=int, default=342)
    ap.add_argument("--participant", type=int, default=None)
    ap.add_argument("--checkpoint", default=os.path.join(
        ROOT, "output", "experiments", "multimodal", "rounD-5s-v6", "model.pt"))
    ap.add_argument("--calibration", default=os.path.join(
        ROOT, "output", "experiments", "multimodal", "rounD-5s-v6", "unknown_calibration.json"))
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--samples", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import numpy as np
    import torch
    torch.set_num_threads(4)
    import avf_config as C
    import phase_zones as P
    from experiments import dataset_registry as reg, levelx_adapter as LA
    from experiments.prediction import calibration as CAL
    from experiments.prediction.baselines import predict_baseline
    from experiments.prediction.predictor import ModelUnavailable, Predictor
    from experiments.solver import action_conditioned_solver as ACS
    from experiments.solver.primitives import pose_from_xz_yaw

    cfg = C.load_config()
    rec_dir = reg.resolve_data_dir(args.dataset, cfg)
    rec = LA.read_recording(args.dataset, rec_dir, int(args.recording))
    ego = int(args.ego)
    if args.participant is None:
        st = (rec["tracks"][ego].get(int(args.frame)) or {})
        ex, ez = st["x"], st["z"]
        cand = [(np.hypot(v["x"] - ex, v["z"] - ez), t) for t, tr in rec["tracks"].items()
                if t != ego and (v := tr.get(int(args.frame)))]
        args.participant = int(min(cand)[1]) if cand else None
    part = int(args.participant) if args.participant is not None else None
    fut = int(round(args.horizon * rec["fps"]))
    win = LA.build_window(args.dataset, int(args.recording), int(args.frame), ego,
                          history_frames=20, future_frames=fut, data_dir=rec_dir, config=cfg)
    ctx = win.online_context()
    ego_dims = ctx.tracks[ego][ctx.frame].dimensions
    params = P._pair_params(dict(P.PHASE_PARAMS_DEFAULT, legacy_mode=False), ego_dims)
    params["t_react"] = 0.7
    params["jerk_mps3"] = 20.0

    batches = {}
    pred_info = {}
    if part is not None:
        # 每个参与者各预测一次（单参与者条件分布）
        for tid in (ego, part):
            try:
                wj = LA.build_window(args.dataset, int(args.recording), int(args.frame), int(tid),
                                     history_frames=20, future_frames=fut,
                                     data_dir=rec_dir, config=cfg)
                if tid == ego:
                    continue
                cal = CAL.load(args.calibration)
                pr = Predictor(checkpoint_path=args.checkpoint, calibration=cal,
                               horizon_s=args.horizon, dt=args.dt, max_hist=12)
                batches[int(tid)] = pr.predict(wj.online_context())
                pred_info[str(tid)] = {"k": batches[int(tid)].k,
                                       "p_unknown": round(float(batches[int(tid)].p_unknown), 6)}
            except ModelUnavailable as exc:
                pred_info[str(tid)] = {"available": False, "reason": exc.reason}
            except Exception as exc:  # noqa: BLE001
                pred_info[str(tid)] = {"available": False, "reason": repr(exc)}
    t0 = time.time()
    if batches:
        res = ACS.solve(ctx, batches, params, horizon_s=args.horizon, dt=args.dt,
                        epsilon=0.05, samples_per_mode=int(args.samples),
                        seed=0, min_samples=2)
    else:
        res = ACS.solve(ctx, {}, params, horizon_s=args.horizon, dt=args.dt,
                        epsilon=0.05, samples_per_mode=int(args.samples), seed=0)
    solve_ms = (time.time() - t0) * 1e3
    d = res.to_dict()
    # 基线假设（CV 退化）对照：仅用于管线检查
    base = None
    if part is not None:
        try:
            b = predict_baseline(ctx, model_type="cv_baseline", horizon_s=args.horizon,
                                 dt=args.dt)
            base = {"k": b.k, "p_unknown": b.p_unknown}
        except Exception as exc:  # noqa: BLE001
            base = {"error": repr(exc)}
    n_actions = d["diagnostics"]["n_actions"]
    n_uc = d["diagnostics"]["n_uc"]
    feasible = sum(1 for a in d["actions"] if a["p_hit"] <= 0.05 + 1e-12)
    out = {"dataset": args.dataset, "recording_id": int(args.recording),
           "frame": int(args.frame), "ego": ego, "participant": part,
           "horizon_s": args.horizon, "dt": args.dt, "samples_per_mode": int(args.samples),
           "prediction": pred_info, "baseline_cv": base,
           "solve": {"phase": d["phase"], "phase_reason": d["phase_reason"],
                     "p_hit0": d["p_hit0"], "a_c": d["a_c"], "a_e": d["a_e"],
                     "aeb": d["aeb"], "no_chance_feasible": d["no_chance_feasible"],
                     "n_actions": n_actions, "n_uc": n_uc, "n_ue": d["diagnostics"]["n_ue"],
                     "n_samples": d["diagnostics"]["n_samples"],
                     "solve_ms": round(solve_ms, 2),
                     "uc_subset_ue": d["diagnostics"]["uc_subset_ue"],
                     "constraint_utilization": round(feasible / max(1, n_actions), 4),
                     "best_uc": d["diagnostics"]["best_uc_action"],
                     "best_ue": d["diagnostics"]["best_ue_action"],
                     "quality_flags": d["quality_flags"],
                     "pair_diagnostics": d["diagnostics"].get("pair_diagnostics"),
                     "p_hit_by_action": dict(list(d["diagnostics"]["p_hit_by_action"].items())[:8])}}
    with open(os.path.join(OUT, "solve.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    s = out["solve"]
    print("窗口：%s rec=%s f=%s ego=%s participant=%s" % (args.dataset, args.recording,
                                                         args.frame, ego, part))
    print("预测：%s｜基线 CV：%s" % (pred_info, base))
    print("求解：phase=%s p_hit0=%.3f A_c=%.3f A_e=%.3f aeb=%s flags=%s"
          % (s["phase"], s["p_hit0"], s["a_c"], s["a_e"], s["aeb"], s["quality_flags"]))
    print("诊断：actions=%d (Uc=%d) samples=%d time=%.1f ms uc⊆ue=%s 约束利用率=%.2f"
          % (s["n_actions"], s["n_uc"], s["n_samples"], s["solve_ms"],
             s["uc_subset_ue"], s["constraint_utilization"]))
    print("写入 %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
