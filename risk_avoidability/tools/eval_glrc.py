#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Merge the same-QTP GLR-C baseline and evaluate it with the existing protocol."""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tools.score_holdout as SH


def main() -> int:
    gl = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "benchmark", "glrc", "shard_*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        for c in d.get("cases", []):
            key = (c["dataset"], int(c["recording"]), int(c["ego"]), int(c["start"]))
            for r in c.get("rows", []):
                gl[key][int(r["frame"])] = float(r["s_glrc"])
    print("glrc cases", len(gl), "rows", sum(len(v) for v in gl.values()))

    src_dir = os.path.join(ROOT, "runs", "benchmark", "cpool_ru")
    out_dir = os.path.join(ROOT, "runs", "benchmark", "cpool_strong")
    os.makedirs(out_dir, exist_ok=True)
    missing = 0
    for p in sorted(glob.glob(os.path.join(src_dir, "*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        for c in d.get("cases", []):
            key = (c["dataset"], int(c["recording"]), int(c["ego"]), int(c["start"]))
            for r in c.get("rows", []):
                v = gl.get(key, {}).get(int(r["frame"]))
                if v is None:
                    missing += 1
                else:
                    r["s_glrc"] = v
        json.dump(d, open(os.path.join(out_dir, os.path.basename(p)), "w", encoding="utf-8"),
                  ensure_ascii=False)
    print("merged", "missing rows", missing)

    SH.ALL = SH.MAIN + SH.EXTRA + [("s_ru", "Ru-Prob"), ("s_glrc", "GLR-C")]
    cases = SH.load([os.path.join(out_dir, "*.json")],
                    ["runs/benchmark/labels_pred/*.json"],
                    ["runs/benchmark/labels_onset/*.json"], 3, 3)
    report = [("ours", "Ours"), ("s_ttc", "TTC"), ("s_thw", "THW"),
              ("s_rss", "RSS"), ("s_ncf_decay", "NC Field"),
              ("s_ttc_qtp", "TTC+QTP"), ("s_ru", "Ru-Prob"), ("s_glrc", "GLR-C")]
    per_ds, macro, usable = SH.evaluate(cases, 0.10, 5.0, report)
    print("\nmacro metrics:")
    for _, name in report:
        m = macro[name]
        print("%-10s TPR %.3f FPR %.3f AUC %.3f TDCR %.3f TTW %.3f warn %.3f"
              % (name, m["TPR"], m["FPR"], m["AUC"], m["TDCR"], m["TTW"], m["TTW_hit"]))
    print("\nper-dataset TPR/AUC (Ours / GLR-C):")
    for ds in usable:
        print("%-6s Ours %.3f/%.3f  GLR-C %.3f/%.3f"
              % (ds, per_ds["Ours"][ds]["TPR"], per_ds["Ours"][ds]["AUC"],
                 per_ds["GLR-C"][ds]["TPR"], per_ds["GLR-C"][ds]["AUC"]))

    boot = SH.bootstrap(cases, 0.10, 5.0, 400, report, seed=20261209)
    paired = {}
    for _, name in report[1:]:
        row = {}
        for metric in ("TPR", "FPR", "TTW", "TTW_hit", "TDCR", "AUC"):
            d = np.asarray(boot["Ours"][metric]) - np.asarray(boot[name][metric])
            lo, hi = np.quantile(d, [0.025, 0.975])
            row[metric] = {"delta": float(d.mean()), "lo": float(lo), "hi": float(hi),
                           "sig": bool(lo > 0 or hi < 0)}
        paired[name] = row
        print("vs %-10s TPR %+.3f [%+.3f,%+.3f] AUC %+.3f [%+.3f,%+.3f]"
              % (name, row["TPR"]["delta"], row["TPR"]["lo"], row["TPR"]["hi"],
                 row["AUC"]["delta"], row["AUC"]["lo"], row["AUC"]["hi"]))

    out = {"n_cases": len(cases), "macro": macro, "per_dataset": per_ds,
           "paired_vs_ours": paired,
           "std": {name: {k: float(np.std(boot[name][k]))
                          for k in ("TPR", "FPR", "TTW", "TTW_hit", "TDCR", "AUC")}
                   for _, name in report}}
    path = os.path.join(ROOT, "runs", "benchmark", "results_clean_strong.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
