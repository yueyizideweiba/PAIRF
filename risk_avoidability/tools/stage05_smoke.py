#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 5 冒烟：KG 校正支路（真实数据）+ 旧 KG 接口回归 + 离线隔离 + LRP 口径。

产物 `output/migration/stage05/`：pipeline.json、artifacts/（calibrator/events/evidence/
replay）、legacy_kg.json、offline_demo.json、lrp_demo.json。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(ROOT, "output", "migration", "stage05")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    import torch
    torch.set_num_threads(4)
    import avf_config as C
    import phase_zones as P
    from dataclasses import replace as _rep
    from experiments import dataset_registry as reg, levelx_adapter as LA
    from experiments.kg_correction import lrp_correct as LRPC, offline as OFF
    from experiments.kg_correction import pipeline as PIPE
    from experiments.outputs import serialize as SER
    from experiments.prediction import calibration as CAL
    from experiments.prediction.predictor import Predictor

    cfg = C.load_config()
    rec_dir = reg.resolve_data_dir("rounD", cfg)
    ego, part, base = 342, 51, 2000
    frames = list(range(base - 4, base + 1))
    pr = Predictor(checkpoint_path=os.path.join(
        ROOT, "output", "experiments", "multimodal", "rounD-5s-v6", "model.pt"),
        calibration=CAL.load(os.path.join(
            ROOT, "output", "experiments", "multimodal", "rounD-5s-v6",
            "unknown_calibration.json")), horizon_s=5.0, dt=0.2, max_hist=12)
    wins, preds = [], {}
    for f in frames:
        w = LA.build_window("rounD", 0, int(f), ego, history_frames=20,
                            future_frames=125, data_dir=rec_dir, config=cfg)
        wins.append(w)
        ctx = w.online_context()
        preds[int(f)] = {part: pr.predict(_rep(ctx, ego_id=part))}
    res = PIPE.run(wins, preds, params=dict(P.PHASE_PARAMS_DEFAULT, legacy_mode=False),
                   base_epsilon=0.05,
                   epsilon_policy={"max_step": 0.03,
                                   "weights": {"T1": 0.004, "T2": 0.003,
                                               "T3": 0.005, "T4": 0.006}})
    paths = PIPE.save_artifacts(res, os.path.join(OUT, "artifacts"))
    data, nulls = SER.sanitize(res)
    data["nulls"] = nulls
    with open(os.path.join(OUT, "pipeline.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, allow_nan=False)
    print("KG 校正：frames=%d events=%d ε_final=%.3f replay=%s"
          % (res["n_frames"], len(res["events"]), res["epsilon_final"],
             res["replay_hash"]))
    print("  guards=%s" % res["guards"])
    print("  phases=%s" % [r["phase"] for r in res["records"]])
    print("  events=%s" % [e["type"] for e in res["events"]])
    print("  corrector=%s" % [(k, v.get("status")) for k, v in
                              res["records"][-1]["corrections"].items()])

    # ---- LRP 三口径（abstain 路径来自真实数据；corrected 路径用显式 demo 误差）
    raw = {"t_lrp_p10": 1990.0, "t_lrp_p50": 1992.0, "t_lrp_p90": 1996.0,
           "status": "ok", "abstain": False}
    demo_errors = [{"predicted": 1990, "actual": 1992},
                   {"predicted": 1991, "actual": 1994},
                   {"predicted": 1988, "actual": 1990}]
    lrp_demo = {"real_raw_forecast": {"status": "abstain",
                                      "reason": "history_insufficient"},
                "with_three_realized_errors(demo)": LRPC.correct(raw, demo_errors, 1998),
                "without_evidence": LRPC.correct(raw, [], 1998)}
    with open(os.path.join(OUT, "lrp_demo.json"), "w", encoding="utf-8") as fh:
        json.dump(SER.serialize(lrp_demo), fh, ensure_ascii=False, indent=2,
                  allow_nan=False)
    print("LRP：with_evidence=%s p10=%s｜no_evidence=%s"
          % (lrp_demo["with_three_realized_errors(demo)"]["status"],
             (lrp_demo["with_three_realized_errors(demo)"]["corrected"] or {}).get("p10"),
             lrp_demo["without_evidence"]["status"]))

    # ---- 离线负样本：可加载/可校准，但禁止注入在线
    off = {"offline": True, "split": "train", "source": "ga2ad_like",
           "samples": [{"id": "neg-1", "mode_probs": [0.5, 0.3, 0.2],
                        "p_unknown": 0.1}]}
    off_path = os.path.join(OUT, "offline_negatives.json")
    with open(off_path, "w", encoding="utf-8") as fh:
        json.dump(off, fh, ensure_ascii=False, indent=2)
    loaded = OFF.load(off_path)
    blocked = None
    try:
        OFF.assert_online_usable(loaded)
    except OFF.OfflineInjectionError as exc:
        blocked = str(exc)
    with open(os.path.join(OUT, "offline_demo.json"), "w", encoding="utf-8") as fh:
        json.dump({"load_ok": bool(loaded), "online_blocked": blocked,
                   "calibration_rows": OFF.to_calibration_records(loaded)},
                  fh, ensure_ascii=False, indent=2)
    print("离线：loaded=True online_blocked=%r" % (blocked is not None))

    # ---- 旧 KG 接口回归（waymo 场景 018）
    import scene_io
    import api_server as A
    tm = scene_io.SceneTM(os.path.join(ROOT, "output", "waymo_eval_14", "018", "018"),
                          fps=10.0)
    A.get_track_manager_or_404 = lambda sid: tm
    legacy = {"graph": A.kg_scene_graph("018", 12),
              "scene": A.kg_scene("018", frame=12, num_frames=6)}
    with open(os.path.join(OUT, "legacy_kg.json"), "w", encoding="utf-8") as fh:
        json.dump({"graph_ok": bool(legacy["graph"].get("success")),
                   "scene_ok": bool(legacy["scene"].get("success")),
                   "scene_keys": sorted(legacy["scene"].keys())[:12]},
                  fh, ensure_ascii=False, indent=2)
    print("旧 KG：graph ok=%s｜scene ok=%s"
          % (legacy["graph"].get("success"), legacy["scene"].get("success")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
