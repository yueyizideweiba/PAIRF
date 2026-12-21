#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 9：四数据集真实管线验收（每数据集一个有效交互窗口）。

候选窗口：未来 3 s 内最近一对参与者的最小净距 <3 m，按最小净距排序；
逐个用动作条件求解器校验，优先选相态非 safe 的窗口（若无，则用最小净距窗口并
如实记录 solver_phase=safe）。

覆盖：路径预检 → 场景检查 → 历史输入 → 基线预测 → 动作条件求解 → 相态/空间/时间
→ KG 全开（两帧）→ MPC 仅 rounD 演示 → ExperimentRunner 保存 + JSON/CSV 导出。
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(ROOT, "output", "migration", "final_acceptance")
RECS = {"highD": 1, "inD": 0, "rounD": 0, "exiD": 0}


def _pair_gap(rec, a, b, f):
    """中心距离（m）。用中心距离而不是"减半车长"：相邻车道同纵向位置时后者会出现
    误导性的负值。交互窗口用未来 3 s 的最小中心距离判定。"""
    sa = rec["tracks"][a].get(f)
    sb = rec["tracks"][b].get(f)
    if sa is None or sb is None:
        return None
    return math.hypot(sb["x"] - sa["x"], sb["z"] - sa["z"])


def _candidates(rec, fps, history=20, horizon_s=3.0, limit=8):
    fut = int(round(horizon_s * fps))
    frames = sorted({f for tr in rec["tracks"].values() for f in tr})
    lo = min(frames) + history
    hi = max(frames) - fut - 1
    out = []
    step = max(5, int(round(0.5 * fps)))
    for f in range(lo, min(hi, lo + 6000), step):
        best = None
        for tid, tr in rec["tracks"].items():
            if tr.get(f) is None:
                continue
            for jd, jr in rec["tracks"].items():
                if jd == tid or jr.get(f) is None:
                    continue
                gap = _pair_gap(rec, tid, jd, f)
                if gap is None:
                    continue
                if best is None or gap < best[0]:
                    best = (gap, int(tid), int(jd))
        if best is None:
            continue
        fut_min = None
        for ff in range(f, min(f + fut, f + 300), 5):
            g = _pair_gap(rec, best[1], best[2], ff)
            if g is not None:
                fut_min = g if fut_min is None else min(fut_min, g)
        if fut_min is None:
            continue
        out.append({"frame": int(f), "future_min_gap_m": round(float(fut_min), 3),
                    "ego": int(best[1]), "other": int(best[2])})
    out.sort(key=lambda x: x["future_min_gap_m"])
    return out[:int(limit)]


def main() -> int:
    os.makedirs(os.path.join(OUT, "pipeline"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "exports"), exist_ok=True)
    import torch
    torch.set_num_threads(4)
    import avf_config as C
    import phase_zones as P
    from experiments import dataset_registry as REG, levelx_adapter as LA
    from experiments import runner as RUN
    from experiments.outputs import lrp as LRP, spatial as SP, temporal as TP
    from experiments.prediction.baselines import predict_baseline
    from experiments.prediction.metrics import min_ade_fde
    from experiments.solver import action_conditioned_solver as ACS
    from experiments.kg_correction import pipeline as KGP
    from experiments.control import controller as CTRL, plant as PLANT
    from experiments.schemas import DatasetSpec, MethodSpec, RunConfig
    from experiments.router import InspectBody, inspect_window

    cfg = C.load_config()
    params = dict(P.PHASE_PARAMS_DEFAULT, legacy_mode=False)
    params.update({"t_react": 0.7, "jerk_mps3": 20.0})
    report = {"schema_version": "final-pipeline/1.0.0", "datasets": {}}
    for name in ("highD", "inD", "rounD", "exiD"):
        rid = RECS[name]
        t0 = time.time()
        row = {"dataset": name, "recording_id": rid, "steps": {},
               "window_selection": []}
        try:
            ddir = REG.resolve_data_dir(name, cfg)
            pre = REG.preflight_recording(name, rid, data_dir=ddir, config=cfg)
            row["steps"]["preflight"] = {"status": pre.status, "fps": pre.fps,
                                         "num_frames": pre.num_frames,
                                         "tracks": pre.track_count,
                                         "reasons": pre.reasons[:3]}
            if pre.status != "ok":
                raise RuntimeError("preflight_not_ok")
            rec = LA.read_recording(name, ddir, rid)
            fps = float(rec["fps"])
            cands = _candidates(rec, fps)
            fut = int(round(3.0 * fps))
            chosen = None
            for c in cands:
                try:
                    ins = inspect_window(InspectBody(
                        dataset=name, data_dir=ddir, recording_id=rid,
                        frame=c["frame"], history_frames=20, horizon_s=3.0,
                        ego=c["ego"]))
                    ego = int(ins["ego_selected"])
                    win = LA.build_window(name, rid, c["frame"], ego,
                                          history_frames=20, future_frames=fut,
                                          data_dir=ddir, config=cfg)
                    ctx = win.online_context()
                    batch = predict_baseline(ctx, model_type="cv_baseline",
                                             horizon_s=3.0, dt=0.2)
                    preds = {}
                    # 必须覆盖选窗时的交互对象；再按 ego 距离补最近的参与者。
                    cur_f = int(ctx.frame)
                    ego_st = (ctx.tracks.get(ego) or {}).get(cur_f)
                    wanted = []
                    if c.get("other") is not None and int(c["other"]) != ego:
                        wanted.append(int(c["other"]))
                    if ego_st is not None:
                        rest = sorted(
                            (int(t) for t in ctx.track_ids
                             if int(t) != ego and (ctx.tracks.get(int(t)) or {}).get(cur_f)
                             is not None),
                            key=lambda t: math.hypot(
                                ctx.tracks[t][cur_f].position[0] - ego_st.position[0],
                                ctx.tracks[t][cur_f].position[1] - ego_st.position[1]))
                        wanted.extend(t for t in rest if t not in wanted)
                    for pid in wanted[:5]:
                        try:
                            preds[pid] = predict_baseline(
                                dataclasses.replace(ctx, ego_id=pid),
                                model_type="cv_baseline", horizon_s=3.0, dt=0.2)
                        except Exception:  # noqa: BLE001
                            continue
                    if not preds:
                        row["window_selection"].append({
                            "frame": c["frame"], "ego": ego,
                            "future_min_center_m": c["future_min_gap_m"],
                            "skip": "no_participant_prediction"})
                        continue
                    res = ACS.solve(ctx, preds, params, horizon_s=3.0, dt=0.2,
                                    epsilon=0.05, samples_per_mode=8, min_samples=1)
                    row["window_selection"].append({
                        "frame": c["frame"], "ego": ego,
                        "future_min_center_m": c["future_min_gap_m"],
                        "phase": res.phase, "p_hit0": round(res.p_hit0, 4),
                        "n_actions": len(res.action_risks)})
                    # 优先选"事前冲突"（warning/danger），其次 occurrence，最后 impact/safe
                    score = {"warning": 0, "danger": 1, "occurrence": 2,
                             "impact": 3, "safe": 4}.get(res.phase, 5)
                    if chosen is None:
                        chosen = (score, c, ins, win, ctx, batch, preds, res)
                    elif score < chosen[0]:
                        chosen = (score, c, ins, win, ctx, batch, preds, res)
                    if score <= 2 and res.p_hit0 > 0.02 and len(res.action_risks) > 0:
                        break
                except Exception as exc:  # noqa: BLE001
                    row["window_selection"].append(
                        {"frame": c["frame"], "error": repr(exc)})
            if chosen is None:
                raise RuntimeError("no_valid_window：所有候选窗口都不可用")
            _, c, ins, win, ctx, batch, preds, res = chosen
            ego = int(win.ego_id)
            frame = int(win.end_frame)
            row["interaction_window"] = {"frame": frame, "ego": ego,
                                         "future_min_center_m": c["future_min_gap_m"],
                                         "other": c.get("other"),
                                         "solver_phase": res.phase,
                                         "note": "中心距离；交互窗口按未来 3 s 最小中心距离排序"}
            row["steps"]["inspect"] = {"fps": ins["fps"],
                                       "valid_window": ins["valid_frame_window"],
                                       "ego_selected": ins["ego_selected"],
                                       "n_nearby": len(ins["nearby_participants"]),
                                       "warnings": ins["warnings"]}
            row["steps"]["history"] = {"history_frames": len(ctx.history_frames),
                                       "tracks": len(ctx.track_ids),
                                       "frames": [int(win.start_frame), int(win.end_frame)]}
            # 预测（截断到 GT 长度，避免形状不一致）
            ego_tr = win.future_ground_truth.get(ego) or {}
            gt = []
            for i in range(len(batch.modes[0].xy)):
                f = int(round(win.end_frame + (i + 1) * batch.dt * fps))
                st = ego_tr.get(f)
                if st is not None:
                    gt.append([st.position[0], st.position[1]])
            k = min(len(gt), len(batch.modes[0].xy))
            m = (min_ade_fde([{"xy": x.xy[:k], "prob": x.prob} for x in batch.modes], gt[:k])
                 if k >= 2 else {"min_ade": None, "min_fde": None})
            row["steps"]["prediction"] = {"method": "cv_baseline", "k": batch.k,
                                          "ade": m.get("min_ade"),
                                          "fde": m.get("min_fde"),
                                          "n_gt_points": k,
                                          "p_unknown": batch.p_unknown,
                                          "mass": round(sum(x.prob for x in batch.modes)
                                                        + batch.p_unknown, 9)}
            res.check()
            row["steps"]["solve"] = {"phase": res.phase,
                                     "p_hit0": round(res.p_hit0, 4),
                                     "a_c": round(res.a_c, 4), "a_e": round(res.a_e, 4),
                                     "aeb": res.aeb,
                                     "n_actions": len(res.action_risks),
                                     "n_preds": len(preds),
                                     "uc_subset_ue": res.diagnostics.get("uc_subset_ue"),
                                     "a_c_le_a_e": bool(res.a_c <= res.a_e + 1e-9)}
            sp = SP.evaluate_spatial(ctx, preds, params, half_m=6.0, res_m=6.0,
                                     epsilon=0.05, horizon_s=3.0, dt=0.2,
                                     samples_per_mode=8, max_cells=9)
            row["steps"]["spatial"] = {"status": sp.get("status"),
                                       "cells": sp.get("cells"),
                                       "danger_envelope":
                                       sp.get("danger_envelope", {}).get("valid"),
                                       "epsilon": sp.get("epsilon")}
            tp = TP.evaluate_sequence([(frame, res)], fps=fps, t_react=0.7, epsilon=0.05)
            gt_lrp = RUN._gt_lrp(win, params, 3.0)
            lrp = LRP.assemble(tp.get("criterion_lrp"), tp.get("criterion_lrp_status"),
                               tp.get("criterion_lrp_reason"), None, gt_lrp)
            row["steps"]["temporal"] = {
                "criterion_lrp": tp.get("criterion_lrp"),
                "criterion_status": tp.get("criterion_lrp_status"),
                "wcs_status": tp.get("wcs_status"), "tai_status": tp.get("tai_status"),
                "gt_lrp": lrp["gt_lrp"]}
            try:
                prev = LA.build_window(name, rid, frame - 1, ego, history_frames=20,
                                       future_frames=fut, data_dir=ddir,
                                       config=cfg).online_context()
                pv = {}
                for pid in preds:
                    pv[pid] = predict_baseline(dataclasses.replace(prev, ego_id=pid),
                                               model_type="cv_baseline",
                                               horizon_s=3.0, dt=0.2)
                kg = KGP.run([prev, ctx], {frame - 1: pv, frame: preds}, params=params,
                             base_epsilon=0.05)
                row["steps"]["kg"] = {"events": len(kg["events"]),
                                      "event_types": [e["type"] for e in kg["events"]][:8],
                                      "epsilon": [kg["records"][0]["epsilon"]["epsilon_before"],
                                                  kg["epsilon_final"]],
                                      "guards": kg["guards"],
                                      "replay": kg["replay_hash"]}
            except Exception as exc:  # noqa: BLE001
                row["steps"]["kg"] = {"status": "unavailable", "reason": repr(exc)}
            if name == "rounD":
                try:
                    ctx2 = LA.build_window(name, rid, frame + 1, ego, history_frames=20,
                                           future_frames=fut, data_dir=ddir,
                                           config=cfg).online_context()
                    st = ctx.tracks[ego][int(frame)]
                    st0 = PLANT.EgoState(x=st.position[0], z=st.position[1],
                                         speed=math.hypot(*st.velocity), yaw=st.yaw,
                                         dims=st.dimensions)

                    def _solve(c, p, eps):
                        return ACS.solve(c, p, params, horizon_s=3.0, dt=0.2,
                                         epsilon=eps, samples_per_mode=8, min_samples=1)

                    def _pred(c):
                        st_c = (c.tracks.get(ego) or {}).get(int(c.frame))
                        ids = sorted(
                            (int(t) for t in c.track_ids
                             if int(t) != ego
                             and (c.tracks.get(int(t)) or {}).get(int(c.frame)) is not None),
                            key=lambda t: (math.hypot(
                                c.tracks[t][int(c.frame)].position[0] - st_c.position[0],
                                c.tracks[t][int(c.frame)].position[1] - st_c.position[1])
                                if st_c is not None else 0.0))
                        return {pid: predict_baseline(dataclasses.replace(c, ego_id=pid),
                                                      model_type="cv_baseline",
                                                      horizon_s=3.0, dt=0.2)
                                for pid in ids[:5]}
                    mpc = CTRL.run_closed_loop(
                        [ctx, ctx2], ego, st0, params,
                        cfg={"epsilon": 0.05, "exec_dt": 1.0 / fps, "delay_s": 0.2},
                        predict_fn=_pred, solve_fn=_solve, seed=0)
                    recs = mpc["records"]
                    row["steps"]["mpc"] = {
                        "frames": len(recs),
                        "executed_steps": [r["executed_steps"] for r in recs],
                        "policies": [r["policy"] for r in recs],
                        "logs": mpc["logs"], "asm": mpc["asm"]["active"],
                        "residual_kept": "residual_risk" in recs[0]}
                except Exception as exc:  # noqa: BLE001
                    row["steps"]["mpc"] = {"status": "unavailable", "reason": repr(exc)}
            base = os.path.join(OUT, "runs", name)
            rcfg = RunConfig(datasets=[DatasetSpec(name=name, data_dir=ddir,
                                                  recordings=[rid])],
                             methods=[MethodSpec(name="cv_baseline", kind="baseline",
                                                 predictor="cv")],
                             out_dir=base, start_frame=frame,
                             max_windows_per_recording=1, history_frames=20,
                             horizon_s=3.0, dt_pred=0.2, epsilon=0.05,
                             samples_per_mode=8, seed=0, resume=False)
            rr = RUN.ExperimentRunner(rcfg).run()
            row["steps"]["save"] = {"status": rr["status"],
                                    "run_dir": os.path.relpath(rr["run_dir"], ROOT),
                                    "windows": rr.get("n_completed")}
            if os.path.isfile(os.path.join(rr["run_dir"], "metrics.json")):
                shutil.copy(os.path.join(rr["run_dir"], "metrics.json"),
                            os.path.join(OUT, "exports", "%s_metrics.json" % name))
            if os.path.isfile(os.path.join(rr["run_dir"], "summary.csv")):
                shutil.copy(os.path.join(rr["run_dir"], "summary.csv"),
                            os.path.join(OUT, "exports", "%s_summary.csv" % name))
            row["steps"]["export"] = {
                "json": os.path.isfile(os.path.join(OUT, "exports",
                                                    "%s_metrics.json" % name)),
                "csv": os.path.isfile(os.path.join(OUT, "exports",
                                                   "%s_summary.csv" % name))}
        except Exception as exc:  # noqa: BLE001
            row["error"] = repr(exc)
            row["traceback"] = traceback.format_exc()[-1500:]
            print("ERROR", name, repr(exc))
        row["elapsed_s"] = round(time.time() - t0, 2)
        report["datasets"][name] = row
        print("%-6s %s  phase=%s  gap=%s  %.1fs" % (
            name, "ok" if "error" not in row else "ERROR",
            (row.get("steps", {}).get("solve") or {}).get("phase"),
            (row.get("interaction_window") or {}).get("future_min_gap_m"),
            row["elapsed_s"]))
    perf = {"schema_version": "final-model-performance/1.0.0",
            "status": "not_validated",
            "reason": ("没有合格训练权重与独立校准器；rounD-5s-v6 是 smoke 权重"
                       "（n=13，明显弱于 CV 基线），不能当正式模型"),
            "smoke_evidence": None,
            "required_for_formal": [
                "按 recording 划分的训练集（数百窗口以上）",
                "独立 val 校准器（p_u）与 test 评测",
                "每数据集分别训练/评测，不能跨数据集复用权重"],
            "training_command_example": (
                "python tools/train_multimodal.py --dataset rounD --recordings 10 "
                "--samples 8 --stride 500 --history 12 --epochs 6 --horizon 5.0 "
                "--out output/experiments/multimodal/<run-name>")}
    mp = os.path.join(ROOT, "output", "experiments", "multimodal", "rounD-5s-v6",
                      "metrics.json")
    if os.path.isfile(mp):
        m = json.load(open(mp, encoding="utf-8"))
        t = m.get("test_all_modes") or m.get("test") or {}
        perf["smoke_evidence"] = {"kind": m.get("kind"),
                                  "n_samples": m.get("n_samples"),
                                  "test": {kk: t.get(kk) for kk in
                                           ("n", "min_ade_m", "min_fde_m", "available")},
                                  "baselines": {k: {kk: (v or {}).get(kk)
                                                    for kk in ("n", "min_ade_m", "min_fde_m")}
                                                for k, v in (m.get("baselines_all_modes")
                                                             or m.get("baselines")
                                                             or {}).items()},
                                  "note": "smoke：只证明链路能跑，不构成性能验收；"
                                          "指标使用全部 K 模态（min_mode_prob=0）"}
    with open(os.path.join(OUT, "model_performance.json"), "w", encoding="utf-8") as fh:
        json.dump(perf, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "pipeline_results.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    ok = all("error" not in v for v in report["datasets"].values())
    print("pipeline:", "ok" if ok else "some datasets failed")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
