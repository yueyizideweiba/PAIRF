#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 6 冒烟：真实数据上的闭环 MPC + Executable-LRP probe + ASM + 日志。

产物 `output/migration/stage06/`：controller.json、executable_lrp.json、README 由脚本外写。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(ROOT, "output", "migration", "stage06")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    import torch
    torch.set_num_threads(4)
    import avf_config as C
    import phase_zones as P
    from dataclasses import replace as _rep
    from experiments import dataset_registry as reg, levelx_adapter as LA
    from experiments.control import asm as ASM, executable_lrp as EXL
    from experiments.control import controller as CTRL, plant as PLANT
    from experiments.outputs import serialize as SER
    from experiments.prediction import calibration as CAL
    from experiments.prediction.predictor import Predictor
    from experiments.solver import action_conditioned_solver as ACS

    cfg = C.load_config()
    rec_dir = reg.resolve_data_dir("rounD", cfg)
    ego, part, base = 53, 48, 2000
    frames = list(range(base, base + 30))
    pr = Predictor(checkpoint_path=os.path.join(
        ROOT, "output", "experiments", "multimodal", "rounD-5s-v6", "model.pt"),
        calibration=CAL.load(os.path.join(
            ROOT, "output", "experiments", "multimodal", "rounD-5s-v6",
            "unknown_calibration.json")), horizon_s=5.0, dt=0.2, max_hist=12)
    params = dict(P.PHASE_PARAMS_DEFAULT, legacy_mode=False)
    params.update({"t_react": 0.7, "jerk_mps3": 20.0, "model_dt": 0.2})
    ctxs, preds = [], {}
    st0 = None
    for f in frames:
        w = LA.build_window("rounD", 0, int(f), ego, history_frames=20,
                            future_frames=125, data_dir=rec_dir, config=cfg)
        c = w.online_context()
        ctxs.append(c)
        p = {}
        est = c.tracks[ego][int(f)]
        others_sorted = sorted(
            [int(t) for t in c.track_ids if int(t) != ego and int(f) in c.tracks.get(int(t), {})],
            key=lambda t: ((c.tracks[t][int(f)].position[0] - est.position[0]) ** 2
                           + (c.tracks[t][int(f)].position[1] - est.position[1]) ** 2))
        for pid in others_sorted[:3]:
            p[pid] = pr.predict(_rep(c, ego_id=pid))
        preds[int(f)] = p
        if st0 is None:
            st = c.tracks[ego][int(f)]
            st0 = PLANT.EgoState(x=float(st.position[0]), z=float(st.position[1]),
                                 speed=float((st.velocity[0] ** 2 + st.velocity[1] ** 2) ** 0.5),
                                 yaw=float(st.yaw),
                                 dims=tuple(float(x) for x in st.dimensions))

    def solve(c, p, eps):
        return ACS.solve(c, p, params, horizon_s=5.0, dt=0.2, epsilon=eps,
                         samples_per_mode=2, min_samples=1)

    res = CTRL.run_closed_loop(ctxs, ego, st0, params,
                               cfg={"epsilon": 0.05, "exec_dt": 1.0 / 25.0,
                                    "model_dt": 0.2, "delay_s": 0.2,
                                    "cost": {"dt": 0.2}},
                               predict_fn=lambda c: preds[int(c.frame)],
                               solve_fn=solve, seed=0)
    data, nulls = SER.sanitize(res)
    data["nulls"] = nulls
    with open(os.path.join(OUT, "controller.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, allow_nan=False)
    print("闭环：frames=%d phases=%s" % (len(res["records"]),
                                        [r["phase"] for r in res["records"]]))
    print("  policies=%s" % [r["policy"] for r in res["records"]])
    print("  logs=%s" % res["logs"])
    print("  guards=%s｜replay=%s" % (res["guards"], res["replay_hash"]))
    print("  第一步：%s" % [(r["first_step"].get("a_long"),
                            r["first_step"].get("friction_utilization"),
                            r["first_step"].get("reaction_phase"))
                           for r in res["records"]])

    # ---- Executable-LRP：在隔离副本上做闭环 probe（真正的 run_closed_loop 子序列）
    def probe_at(frame):
        idx = frames.index(int(frame))
        if idx >= len(ctxs) - 1:
            return {"success": False, "reason": "not_enough_frames"}
        sub = ctxs[idx:]
        r = CTRL.run_closed_loop(sub, ego, PLANT.EgoState(
            x=res["records"][idx]["state_before"]["x"],
            z=res["records"][idx]["state_before"]["z"],
            speed=res["records"][idx]["state_before"]["speed"],
            yaw=res["records"][idx]["state_before"]["yaw"], dims=st0.dims),
            params, cfg={"epsilon": 0.05, "exec_dt": 0.04, "model_dt": 0.2},
            predict_fn=lambda c: preds[int(c.frame)], solve_fn=solve, seed=0)
        return {"success": r["logs"]["actual_collisions"] == 0,
                "min_gap_m": r["logs"]["min_gap_m"],
                "reason": None if r["logs"]["actual_collisions"] == 0 else "collision_in_probe"}

    before = json.dumps([len(c.tracks) for c in ctxs])
    exl = EXL.probe(frames[-1], frames, probe_at,
                    hash_fn=lambda: before, offline_ground_truth=True)
    exl["note"] = ("数据集回放：其它参与者由环境真值推进，probe 只作离线可执行性验证；"
                   "场景哈希未变化=" + str(exl["scene_restored"]))
    with open(os.path.join(OUT, "executable_lrp.json"), "w", encoding="utf-8") as fh:
        json.dump(SER.serialize(exl), fh, ensure_ascii=False, indent=2, allow_nan=False)
    print("Executable-LRP：%s（尝试 %d 帧，恢复=%s，AEB回滚=%s）"
          % (exl["executable_lrp"], exl["n_attempts"], exl["scene_restored"],
             exl["aeb_rollback"]))
    print("ASM：active=%s events=%s" % (res["asm"]["active"], res["asm"]["events"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
