#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""只跑 A 段几何预筛，扩充对比实验的候选案例池。

与 `tools/scan_cases.py` 的区别：不跑 B 段（求解器复评）。B 段按"风险曲线讲不讲
得出故事"排序，用它选对比实验的样本等于**用本方法的输出挑样本**，是选择性偏差。
对比实验必须只用与所有方法无关的几何规则抽样，这正是 RiskNet 所说的
"rule-based filtering process to extract candidate risk intervals"。

用法：
    python3 tools/scan_candidates.py --dataset rounD --recordings 0 1 2 ... \
        --top 5 --out runs/benchmark/cands_rounD.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from tools import paper_cases as PC  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--recordings", type=int, nargs="+", required=True)
    ap.add_argument("--window", type=int, default=250)
    ap.add_argument("--top", type=int, default=5, help="每个 recording 保留几个")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = C.load_config()
    dd = REG.resolve_data_dir(a.dataset, cfg)
    out = []
    for rid in a.recordings:
        try:
            cands = PC.prefilter(a.dataset, rid, dd, window_frames=a.window,
                                 top_k=a.top, verbose=False)
        except Exception as exc:  # noqa: BLE001
            print("  recording %d 跳过：%r" % (rid, exc))
            continue
        for c in cands:
            out.append(c.as_dict())
        print("  recording %-3d → %d 个候选" % (rid, len(cands)), flush=True)
    out.sort(key=lambda d: -float(d.get("geo_score") or 0.0))
    p = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump({"dataset": a.dataset, "recordings": a.recordings,
               "stage": "geometric_prefilter_only", "all": out},
              open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("候选池 %d → %s" % (len(out), p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
