#!/usr/bin/env python
"""把实验产物（windows/*.json）汇成离线样本集（Stage 5 的离线负样本）。

数据来源是**本项目自己的实验产物**（不是 GA2AD）：同一窗口既有风险标签，
也有是否真实接触。`offline.py` 只允许它做训练/校准，不能注入在线 KG。

用法：
    python tools/build_offline_dataset.py \
        --runs output/experiments/studio output/experiments/multimodal \
        --split train --out output/offline/negatives_train.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

from experiments.kg_correction import offline as OFF  # noqa: E402


def _rows_from_run(run_dir: str):
    out = []
    for p in sorted(glob.glob(os.path.join(run_dir, "windows", "*.json"))):
        try:
            with open(p, encoding="utf-8") as fh:
                out.append(json.load(fh))
        except Exception as exc:  # noqa: BLE001
            print("skip", p, repr(exc)[:60])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="实验产物根目录；会递归找 <run>/windows/*.json 与 <run>/*/windows/*.json")
    ap.add_argument("--split", default="train", choices=("train", "val", "test"))
    ap.add_argument("--min-p-hit", type=float, default=0.0,
                    help="只保留 p_hit0 ≥ 该值的可疑窗口（负样本挖掘）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for root in args.runs:
        rows.extend(_rows_from_run(root))
        rows.extend(_rows_from_run(os.path.join(root, "")))
        for sub in sorted(glob.glob(os.path.join(root, "*", "windows"))):
            for p in sorted(glob.glob(os.path.join(sub, "*.json"))):
                try:
                    with open(p, encoding="utf-8") as fh:
                        rows.append(json.load(fh))
                except Exception:  # noqa: BLE001
                    continue
    if not rows:
        print("没有找到任何窗口产物")
        return 1
    rec = OFF.from_experiment_rows(rows, source="internal_experiment_runs",
                                   split=args.split, min_p_hit=args.min_p_hit)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1)
    print(json.dumps(OFF.summarize(rec), ensure_ascii=False, indent=2))
    print("written", args.out, "n", len(rec["samples"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
