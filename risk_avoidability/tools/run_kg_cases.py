#!/usr/bin/env python
"""在 12 个论文案例上跑 KG 开/关的配对实验（主结果与消融都缺这一行）。

为什么要配对跑：runs/paper/*.json 是 `tools/run_paper_sequence.py` 产的，那条
路径根本不进 KG，所以报告里"风险预算自适应"没有任何实测支撑。这里用**同一个
runner、同一批窗口、同一个预测器与求解器**，只切换 `--use-kg`，两次结果之差
才能归因到 KG，而不是归因到换了代码路径。

帧对齐：论文案例的 series 是每 2 帧取 1（0.08 s），125 个点覆盖 250 帧。
因此这里固定 `--stride 2 --frames 125`，与 runs/paper 的帧号逐一对应。

用法（在项目根、已 source tools/_env.sh 的机器上）：
    python tools/run_kg_cases.py --conditions off kg
    # 结果是 runs/kg_cases/{off,kg}/<dataset>/r<rec>_e<ego>/windows/*.json

成本：24 次运行 × 125 帧。每帧一次预测 + 一次求解，量级十几分钟。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = os.path.join(ROOT, "runs", "paper")
CKPT = os.path.join(ROOT, "runs", "models", "qtp.pt")
CONF = os.path.join(ROOT, "runs", "models", "conformal_qtp.json")
GATE = None      # (tau, k, window)；None = 不开 LRP 边界门控
GATE_LANE = True  # 边界面间距是否车道感知（False = 复现旧各向同性口径）


def load_cases(datasets):
    out = []
    for ds in datasets:
        path = os.path.join(CASES, "cases_%s.json" % ds)
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        for c in d["picked"]:
            out.append({
                "dataset": ds,
                "recording": int(c["recording"]),
                "ego": int(c["ego"]),
                "start": int(c["start"]),
                "behavior": c.get("behavior", ""),
            })
    return out


def command(case, cond, out_root, python, extra, label=None):
    out = os.path.join(out_root, label or cond, case["dataset"],
                       "r%d_e%d" % (case["recording"], case["ego"]))
    cmd = [python, os.path.join(ROOT, "tools", "run_avoidability_experiment.py"),
           "--datasets", case["dataset"],
           "--recordings", str(case["recording"]),
           "--methods", "qtp",
           "--checkpoint", CKPT,
           "--conformal", CONF,
           "--ego", str(case["ego"]),
           "--start", str(case["start"]),
           "--stride", "2",
           "--frames", "125",
           "--samples", "4",
           "--estimator", "analytic",
           "--unknown-policy", "reachability",
           "--unknown-aggregation", "max",
           "--artifacts", "full",
           "--out", out]
    if cond == "kg":
        cmd.append("--use-kg")
        if GATE:
            cmd.extend(["--use-lrp-gate", "--lrp-gate-tau", str(GATE[0]),
                        "--lrp-gate-k", str(int(GATE[1])),
                        "--lrp-gate-window", str(int(GATE[2]))])
            if not GATE_LANE:
                cmd.append("--no-lrp-gate-lane-aware")
    cmd.extend(extra)
    return cmd, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["highD", "exiD", "inD", "rounD"])
    ap.add_argument("--conditions", nargs="+", default=["off", "kg"],
                    choices=("off", "kg"))
    ap.add_argument("--out-root", default=os.path.join(ROOT, "runs", "kg_cases"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--cases", default="all",
                    help="all 或 ds:rec:ego 逗号分隔的子集，便于先试跑一个案例")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--lrp-gate", nargs=3, type=float, default=None,
                    metavar=("TAU", "K", "WINDOW"),
                    help="kg 臂开启 LRP 边界门控：近 WINDOW 帧中 ≥K 帧 >TAU 则不得判 safe")
    ap.add_argument("--gate-isotropic", action="store_true",
                    help="边界面间距退回各向同性口径（复现旧结果用）")
    ap.add_argument("--out-label", default=None,
                    help="覆盖输出子目录名（默认等于 cond，例如 kg_sem）")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="透传给 run_avoidability_experiment.py 的其余参数")
    a = ap.parse_args()
    global GATE, GATE_LANE
    GATE = tuple(a.lrp_gate) if a.lrp_gate else None
    GATE_LANE = not bool(a.gate_isotropic)

    cases = load_cases(a.datasets)
    if a.cases != "all":
        want = set(a.cases.split(","))
        cases = [c for c in cases
                 if "%s:%d:%d" % (c["dataset"], c["recording"], c["ego"]) in want]

    n_ok = n_fail = 0
    for case in cases:
        for cond in a.conditions:
            cmd, out = command(case, cond, a.out_root, a.python, list(a.extra),
                               label=a.out_label)
            tag = "%s r%d e%d [%s]" % (case["dataset"], case["recording"],
                                       case["ego"], cond)
            if a.dry_run:
                print(" ".join(cmd))
                continue
            print("== %s → %s" % (tag, out), flush=True)
            r = subprocess.run(cmd, cwd=ROOT)
            if r.returncode == 0:
                n_ok += 1
            else:
                n_fail += 1
                print("   ! 失败，返回码 %d" % r.returncode, flush=True)

    if a.dry_run:
        return 0
    print("完成：%d 成功，%d 失败" % (n_ok, n_fail))
    print("下一步：python tools/compare_kg.py --root %s" % a.out_root)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
