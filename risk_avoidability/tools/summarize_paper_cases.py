#!/usr/bin/env python
"""汇总论文用的 12 个案例（runs/paper/*.json）→ 主结果表。

背景：报告里的表 4-3 用的是另一套「每数据集 30 帧」的抽样，其产物已不在磁盘上，
且与图 4-5（12 案例 1499 帧）结论相反。这里直接从 12 个案例的逐帧记录重算，
做到表与图同源、逐帧可查。

用法：
    python3 tools/summarize_paper_cases.py --out runs/paper/summary.json

产物：JSON + 终端打印的 markdown 表。
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHASES = ("safe", "warning", "danger", "occurrence")


def load(ds):
    path = os.path.join(ROOT, "runs", "paper", "%s.json" % ds)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def summarize(ds):
    d = load(ds)
    rows = [f for c in d["cases"] for f in c["series"]]
    phases = collections.Counter(str(f["phase"]) for f in rows)
    p = [float(f["p_hit0"]) for f in rows]
    ac = [float(f["a_c"]) for f in rows]
    ae = [float(f["a_e"]) for f in rows]
    eps = [float(f["epsilon_eff"]) for f in rows]
    thr = [1.0 - e for e in eps]
    # 判据分解：舒适集合失守 / 连紧急集合也失守
    n = len(rows)
    ac_fail = sum(1 for a, t in zip(ac, thr) if a < t - 1e-9)
    ae_fail = sum(1 for a, t in zip(ae, thr) if a < t - 1e-9)
    return {
        "dataset": ds,
        "n_cases": len(d["cases"]),
        "n_frames": n,
        "p_hit0_mean": round(statistics.mean(p), 4),
        "p_hit0_median": round(statistics.median(p), 4),
        "a_c_mean": round(statistics.mean(ac), 3),
        "a_e_mean": round(statistics.mean(ae), 3),
        "epsilon_min": round(min(eps), 4),
        "epsilon_max": round(max(eps), 4),
        "epsilon_median": round(statistics.median(eps), 4),
        "n_eps_above_policy": sum(1 for e in eps if e > 0.05 + 1e-9),
        "ac_fail": ac_fail,
        "ae_fail": ae_fail,
        "phases": {k: int(phases.get(k, 0)) for k in PHASES},
        "phase_share": {k: round(phases.get(k, 0) / n, 3) for k in PHASES},
        "cases": [
            {
                "recording": c["recording"], "ego": c["ego"], "start": c["start"],
                "behavior": c["behavior"], "n_frames": len(c["series"]),
                "p_hit0_max": round(max(float(f["p_hit0"]) for f in c["series"]), 3),
                "phases": dict(collections.Counter(str(f["phase"]) for f in c["series"])),
            }
            for c in d["cases"]
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["highD", "exiD", "inD", "rounD"])
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "paper", "summary.json"))
    a = ap.parse_args()

    rows = [summarize(ds) for ds in a.datasets]
    total = {
        "n_cases": sum(r["n_cases"] for r in rows),
        "n_frames": sum(r["n_frames"] for r in rows),
        "phases": {k: sum(r["phases"][k] for r in rows) for k in PHASES},
        "p_hit0_mean_weighted": round(
            sum(r["p_hit0_mean"] * r["n_frames"] for r in rows)
            / sum(r["n_frames"] for r in rows), 4),
    }
    out = {"rows": rows, "total": total}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    print("| 数据集 | 案例数 | 帧数 | 平均 $P_{hit0}$ | 中位 $P_{hit0}$ | 平均 $A_c$ | 平均 $A_e$ | 相态分布（安全/预警/危险/发生） |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        ph = r["phases"]
        print("| %s | %d | %d | %.4f | %.4f | %.3f | %.3f | %d / %d / %d / %d |" % (
            r["dataset"], r["n_cases"], r["n_frames"], r["p_hit0_mean"],
            r["p_hit0_median"], r["a_c_mean"], r["a_e_mean"],
            ph["safe"], ph["warning"], ph["danger"], ph["occurrence"]))
    t = total["phases"]
    print("| 合计 | %d | %d | — | — | — | — | %d / %d / %d / %d |" % (
        total["n_cases"], total["n_frames"], t["safe"], t["warning"],
        t["danger"], t["occurrence"]))
    print()
    for r in rows:
        print("%s: 舒适集失守 %d/%d，紧急集失守 %d/%d，ε 中位 %.3f，ε>0.05 的帧 %d" % (
            r["dataset"], r["ac_fail"], r["n_frames"], r["ae_fail"],
            r["n_frames"], r["epsilon_median"], r["n_eps_above_policy"]))
    print("→", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
