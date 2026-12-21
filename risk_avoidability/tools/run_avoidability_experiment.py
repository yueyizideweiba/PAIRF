#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""统一可规避性实验 CLI（Stage 7）。

示例：
    $PY tools/run_avoidability_experiment.py \
        --datasets highD,inD --recordings 0 --frames 1 --methods cv,ca,ttc \
        --out output/experiments/stage7-smoke --seed 0

    $PY tools/run_avoidability_experiment.py --config exp.json --resume
    $PY tools/run_avoidability_experiment.py --list-datasets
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


def _methods(arg: str, checkpoint: str = None, calibration: str = None):
    from experiments.schemas import MethodSpec
    out = []
    for name in [x.strip() for x in arg.split(",") if x.strip()]:
        if name in ("cv", "ca", "ttc", "thw", "gap"):
            out.append(MethodSpec(name=name, kind="baseline", predictor=name))
        elif name == "legacy":
            out.append(MethodSpec(name="legacy", kind="baseline", predictor="legacy"))
        elif name in ("main", "gnn_multimodal"):
            out.append(MethodSpec(name="main", kind="main", predictor="gnn_multimodal",
                                  checkpoint=checkpoint, calibration=calibration))
        elif name == "qtp":
            # QTP = 分位数轨迹预测（当前主力模型，与共形层配成 CQR）
            out.append(MethodSpec(name="qtp", kind="main", predictor="qtp",
                                  checkpoint=checkpoint, calibration=calibration))
        elif name in ("v8", "v8_graph_gru"):
            # v8 = Graph-GRU + CTRV/CV 残差（当前四数据集正式模型）
            out.append(MethodSpec(name="v8", kind="main", predictor="v8_graph_gru",
                                  checkpoint=checkpoint, calibration=calibration))
        elif name.startswith("ablation:"):
            ab = name.split(":", 1)[1]
            out.append(MethodSpec(name=name, kind="ablation",
                                  predictor="gnn_multimodal", ablation=ab,
                                  checkpoint=checkpoint, calibration=calibration))
        else:
            raise SystemExit("未知方法 %r" % name)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="RunConfig JSON（优先）")
    ap.add_argument("--datasets", default="highD", help="逗号分隔：highD,inD,rounD,exiD")
    ap.add_argument("--data-dir", action="append", default=[],
                    help="dataset=path，可多次")
    ap.add_argument("--recordings", default=None, help="逗号分隔 recording id")
    ap.add_argument("--methods", default="cv", help="cv,ca,ttc,thw,gap,legacy,main,v8,qtp,ablation:<name>")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--frames", type=int, default=1, help="每 recording 窗口数")
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--stride", type=int, default=60)
    ap.add_argument("--history", type=int, default=20)
    ap.add_argument("--horizon", type=float, default=3.0)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--samples", type=int, default=8,
                    help="每个模态的分布内样本数；默认 8，禁止用 1 个均值样本冒充 h_k")
    ap.add_argument("--ego", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--use-kg", action="store_true")
    ap.add_argument("--use-lrp-gate", action="store_true",
                    help="开启物理 LRP 边界门控（KG 第二通道）：边界持续存在时不得判 safe")
    ap.add_argument("--lrp-gate-tau", type=float, default=0.5)
    ap.add_argument("--lrp-gate-k", type=int, default=2)
    ap.add_argument("--lrp-gate-window", type=int, default=3)
    ap.add_argument("--lrp-gate-lane-aware", dest="lrp_gate_lane_aware",
                    action="store_true", default=True,
                    help="边界面间距只在横向重叠时有定义（默认开）")
    ap.add_argument("--no-lrp-gate-lane-aware", dest="lrp_gate_lane_aware",
                    action="store_false",
                    help="退回各向同性面间距（旧口径）")
    ap.add_argument("--occlusion", choices=["none", "explicit"], default="none")
    ap.add_argument("--use-spatial", action="store_true")
    ap.add_argument("--use-mpc", action="store_true")
    ap.add_argument("--use-asm", action="store_true")
    ap.add_argument("--kg-min-evidence", type=int, default=20,
                    help="KG corrector 的最少已兑现样本数（短序列可下调，统计可信度随之下降）")
    ap.add_argument("--kg-min-per-mode", type=int, default=5)
    ap.add_argument("--unknown-aggregation", default="max",
                    choices=("max", "independent"),
                    help="场景级未知质量聚合：max=最坏单参与者（默认），independent=1-Π 连乘")
    ap.add_argument("--unknown-policy", default="reachability",
                    choices=("reachability", "upper_bound", "calibrated"),
                    help="未知质量计入方式：reachability=p_u×P(contact|miss)（默认）；"
                         "upper_bound=把未命中全算作碰撞（消融）")
    ap.add_argument("--unknown-evidence", default=None,
                    help="calibrated 口径的 evidence JSON（tools/calibrate_unknown.py 产出）")
    ap.add_argument("--estimator", default="analytic", choices=("analytic", "mc"),
                    help="碰撞概率估计量：analytic=解析高斯积分（默认）；mc=蒙特卡洛计数（消融）")
    ap.add_argument("--conformal", default=None,
                    help="共形预测区域校准 JSON（tools/calibrate_conformal.py 的产物）")
    ap.add_argument("--max-workers", type=int, default=1)
    ap.add_argument("--artifacts", default="summary", choices=("summary", "full"))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--list-datasets", action="store_true")
    args = ap.parse_args()

    from experiments import dataset_registry as REG
    if args.list_datasets:
        print(json.dumps({d: REG.preflight_dataset(d) for d in REG.DATASETS},
                         ensure_ascii=False, indent=2, default=str))
        return 0

    from experiments.schemas import DatasetSpec, RunConfig
    if args.config:
        with open(args.config, encoding="utf-8") as fh:
            cfg = RunConfig.from_dict(json.load(fh))
        if args.out:
            cfg.out_dir = args.out
        elif not cfg.out_dir:
            cfg.out_dir = "risk_avoidability/runs/run"
        if args.resume:
            cfg.resume = True
    else:
        overrides = {}
        for kv in args.data_dir:
            k, v = kv.split("=", 1)
            overrides[k] = v
        recs = ([int(x) for x in args.recordings.split(",")]
                if args.recordings else None)
        cfg = RunConfig(
            datasets=[DatasetSpec(name=d.strip(), data_dir=overrides.get(d.strip()),
                                  recordings=recs)
                      for d in args.datasets.split(",") if d.strip()],
            methods=_methods(args.methods, args.checkpoint, args.calibration),
            out_dir=(args.out or "risk_avoidability/runs/run"), start_frame=args.start, frame_stride=args.stride,
            max_windows_per_recording=args.frames, history_frames=args.history,
            horizon_s=args.horizon, dt_pred=args.dt, epsilon=args.epsilon,
            samples_per_mode=args.samples, ego=args.ego, seed=args.seed,
            resume=args.resume, use_kg=args.use_kg, occlusion=args.occlusion,
            use_lrp_gate=args.use_lrp_gate, lrp_gate_tau=args.lrp_gate_tau,
            lrp_gate_k=args.lrp_gate_k, lrp_gate_window=args.lrp_gate_window,
            lrp_gate_lane_aware=args.lrp_gate_lane_aware,
            use_spatial=args.use_spatial, use_mpc=args.use_mpc,
            use_asm=args.use_asm, max_workers=args.max_workers,
            kg_min_evidence=args.kg_min_evidence,
            kg_min_per_mode=args.kg_min_per_mode,
            unknown_aggregation=args.unknown_aggregation,
            estimator=args.estimator,
            conformal=args.conformal,
            unknown_policy=args.unknown_policy,
            unknown_evidence=args.unknown_evidence,
            artifacts=args.artifacts)
    errs = cfg.validate()
    if errs:
        print("配置错误：%s" % "; ".join(errs), file=sys.stderr)
        return 2
    from experiments.runner import ExperimentRunner
    runner = ExperimentRunner(cfg, log_fn=lambda m: print(m, flush=True))
    res = runner.run()
    summary = {"status": res["status"], "run_dir": res["run_dir"],
               "fingerprint": res["fingerprint"], "n_windows": res["n_windows"],
               "n_completed": res["n_completed"], "elapsed_s": res["elapsed_s"],
               "errors": len(res["errors"]), "replay_hash": res["replay_hash"],
               "metrics_available": {
                   ds: {m: {k: v.get("available") for k, v in mb.items()
                            if isinstance(v, dict)}
                        for m, mb in block.get("methods", {}).items()}
                   for ds, block in res["report"]["datasets"].items()}}
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    else:
        print("\n完成：%s" % summary["status"])
        print("产物：%s" % summary["run_dir"])
        print("窗口：%s/%s｜耗时：%.1fs｜错误：%s"
              % (summary["n_completed"], summary["n_windows"],
                 summary["elapsed_s"], summary["errors"]))
        print("replay_hash：%s" % summary["replay_hash"])
        for ds, block in res["report"]["datasets"].items():
            for m, mb in block.get("methods", {}).items():
                print("  %s/%s: %s" % (ds, m,
                                       {k: v.get("available") for k, v in mb.items()
                                        if isinstance(v, dict)}))
    return 0 if res["status"] in ("succeeded", "cancelled") else 1


if __name__ == "__main__":
    raise SystemExit(main())
