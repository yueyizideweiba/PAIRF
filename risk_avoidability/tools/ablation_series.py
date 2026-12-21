#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""四臂的**时序**对比：逐帧解同一个案例，记录 p_hit0 / a_c / a_e / 相态。

为什么需要它
------------
热力图是单帧快照，而且很容易选到一个"四臂全判 occurrence"的饱和帧（峰值帧就
是这样），看上去消融毫无差别。时序把分歧暴露出来：实测 rounD 案例1 的 125 帧里，
wo_ru 有 125 帧判 occurrence 而完整方法只有若干帧，差别在曲线上一目了然。

它同时是**选帧工具**：`--report` 会列出四臂相态不全相同的帧，热力图就该挑那些帧。

ε 的处理
--------
ε 取该帧 `series` 里的 `epsilon_eff`（时序知识图谱给出）。ε 不是被消融的组件，
四个臂必须共用同一个阈值，否则比较的是两件事。

用法
----
    source tools/_env.sh && export RISK_REPO_ROOT=$P
    python tools/ablation_series.py --dataset rounD --case 1 --stride 2
    python tools/ablation_series.py --dataset rounD --case 1 --report
产物：runs/paper/abl_series_<ds>_<case>.json
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402
from experiments.prediction import conformal as CF  # noqa: E402
from experiments.prediction.baselines import predict_baseline  # noqa: E402
from experiments.solver import action_conditioned_solver as ACS  # noqa: E402
from tools import paper_cases as PC  # noqa: E402
from tools.ablation_fields import ARMS, HORIZON, DT  # noqa: E402

ORDER = ["full", "wo_qtp", "wo_conf", "wo_ru"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--case", type=int, required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--src", default=None)
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "runs/models/qtp.pt"))
    ap.add_argument("--conformal", default=os.path.join(ROOT, "runs/models/conformal_qtp.json"))
    ap.add_argument("--report", action="store_true", help="只打印相态分歧帧")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ds = a.dataset
    src = a.src or os.path.join(ROOT, "runs/paper/%s_gt.json" % ds)
    case = json.load(open(src, encoding="utf-8"))["cases"][a.case]
    cfg = C.load_config()
    dd = REG.resolve_data_dir(ds, cfg)
    rec = LA.read_recording(ds, dd, int(case["recording"]))
    fps = float(rec.get("fps") or 25.0)
    fut = int(round(HORIZON * fps))
    ego = int(case["ego"])

    dst = a.out or os.path.join(ROOT, "runs/paper/abl_series_%s_%d.json" % (ds, a.case))
    if a.report and os.path.isfile(dst):
        doc = json.load(open(dst, encoding="utf-8"))
        rows = doc["rows"]
        div = [r for r in rows if len({r["phase"][k] for k in ORDER}) > 1]
        print("共 %d 帧，相态分歧 %d 帧：" % (len(rows), len(div)))
        for r in div:
            print("  frame %6d  t=%5.1f  ε=%.3f  %s  | p_hit0 %s"
                  % (r["frame"], r["t_s"], r["eps"],
                     "  ".join("%s=%-10s" % (k, r["phase"][k]) for k in ORDER),
                     "  ".join("%.2f" % r["p_hit0"][k] for k in ORDER)))
        for k in ORDER:
            cnt = {}
            for r in rows:
                cnt[r["phase"][k]] = cnt.get(r["phase"][k], 0) + 1
            print("  %-8s 相态分布 %s" % (k, cnt))
        return 0

    predict = PC.make_predictor(a.checkpoint, history=12)
    cal = CF.load(a.conformal) if a.conformal else None
    series = case["series"][::max(1, a.stride)]
    rows = []
    t0 = time.time()
    for n, s in enumerate(series):
        kf, eps = int(s["frame"]), float(s["epsilon_eff"])
        try:
            win = LA.build_window(ds, int(case["recording"]), kf, ego,
                                  history_frames=12, future_frames=fut,
                                  data_dir=dd, config=cfg, require_future=False)
        except Exception:  # noqa: BLE001
            continue
        ctx = win.online_context()
        pids = [int(p) for p in s["participants"]]
        row = {"frame": kf, "t_s": float(s["t_s"]), "eps": eps,
               "p_hit0": {}, "a_c": {}, "a_e": {}, "phase": {}}
        # QTP 只跑一次，共形/非共形共用（deepcopy 后再 apply，避免原地污染）
        base = {}
        for p in pids:
            base[p] = predict(dataclasses.replace(ctx, ego_id=p))
        calibrated = {}
        if cal is not None:
            for p, b in base.items():
                calibrated[p], _ = CF.apply_to_batch(copy.deepcopy(b), cal, group=ds)
        cv = {}
        for p in pids:
            cv[p] = predict_baseline(dataclasses.replace(ctx, ego_id=p),
                                     model_type="cv_baseline",
                                     horizon_s=HORIZON, dt=DT)
        for arm in ORDER:
            v = ARMS[arm]
            B = cv if v["pred"] == "cv" else (calibrated if v["conf"] else base)
            try:
                r = ACS.solve(ctx, dict(B), PC.PARAMS, horizon_s=HORIZON, dt=DT,
                              epsilon=eps, samples_per_mode=4, min_samples=1,
                              seed=0, estimator="analytic",
                              unknown_policy=v["unk"])
            except Exception:  # noqa: BLE001
                continue
            row["p_hit0"][arm] = round(float(r.p_hit0), 5)
            row["a_c"][arm] = round(float(r.a_c), 5)
            row["a_e"][arm] = round(float(r.a_e), 5)
            row["phase"][arm] = r.phase
        if len(row["phase"]) == len(ORDER):
            rows.append(row)
        if n % 10 == 0:
            print("  %d/%d  %.0fs" % (n, len(series), time.time() - t0), flush=True)

    doc = {"dataset": ds, "case": a.case, "ego": ego,
           "recording": int(case["recording"]), "arms": ORDER, "rows": rows}
    json.dump(doc, open(dst, "w"))
    div = sum(1 for r in rows if len({r["phase"][k] for k in ORDER}) > 1)
    print("写出 %s：%d 帧，其中 %d 帧四臂相态不全相同" % (dst, len(rows), div))
    for k in ORDER:
        occ = sum(1 for r in rows if r["phase"][k] == "occurrence")
        saf = sum(1 for r in rows if r["phase"][k] == "safe")
        print("  %-8s occurrence %3d 帧  safe %3d 帧  平均 p_hit0 %.3f"
              % (k, occ, saf, float(np.mean([r["p_hit0"][k] for r in rows]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
