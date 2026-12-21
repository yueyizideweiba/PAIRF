#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Merge the same-QTP Ru-Prob baseline into the 168-window benchmark and score it."""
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
    ru = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "benchmark", "ru_prob", "shard_*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        for c in d.get("cases", []):
            key = (c["dataset"], int(c["recording"]), int(c["ego"]), int(c["start"]))
            for r in c.get("rows", []):
                ru[key][int(r["frame"])] = float(r["s_ru"])
    print("ru cases", len(ru), "rows", sum(len(v) for v in ru.values()))

    # Write a merged copy of the per-frame products, preserving all existing fields.
    out_dir = os.path.join(ROOT, "runs", "benchmark", "cpool_ru")
    os.makedirs(out_dir, exist_ok=True)
    merged = 0
    missing = 0
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "benchmark", "cpool", "*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        for c in d.get("cases", []):
            key = (c["dataset"], int(c["recording"]), int(c["ego"]), int(c["start"]))
            for r in c.get("rows", []):
                v = ru.get(key, {}).get(int(r["frame"]))
                if v is None:
                    missing += 1
                else:
                    r["s_ru"] = v
        out = os.path.join(out_dir, os.path.basename(p))
        json.dump(d, open(out, "w", encoding="utf-8"), ensure_ascii=False)
        merged += 1
    print("merged files", merged, "missing rows", missing)

    # Score exactly like the main protocol, adding the new method to the score table.
    SH.ALL = SH.MAIN + SH.EXTRA + [("s_ru", "Ru-Prob")]
    cases = SH.load([os.path.join(out_dir, "*.json")],
                    ["runs/benchmark/labels_pred/*.json"],
                    ["runs/benchmark/labels_onset/*.json"], 3, 3)
    report = [("ours", "Ours"), ("s_ttc", "TTC"), ("s_thw", "THW"),
              ("s_rss", "RSS"), ("s_ncf_decay", "NC Field"),
              ("s_ttc_qtp", "TTC+QTP"), ("s_ru", "Ru-Prob")]
    per_ds, macro, usable = SH.evaluate(cases, 0.10, 5.0, report)
    print("\nmacro metrics:")
    for _, name in report:
        m = macro[name]
        print("%-10s TPR %.3f FPR %.3f AUC %.3f TDCR %.3f TTW %.3f warn %.3f"
              % (name, m["TPR"], m["FPR"], m["AUC"], m["TDCR"], m["TTW"], m["TTW_hit"]))
    print("\nper-dataset TPR/AUC (Ours vs Ru-Prob):")
    for ds in usable:
        print("%-6s Ours %.3f/%.3f  Ru-Prob %.3f/%.3f"
              % (ds, per_ds["Ours"][ds]["TPR"], per_ds["Ours"][ds]["AUC"],
                 per_ds["Ru-Prob"][ds]["TPR"], per_ds["Ru-Prob"][ds]["AUC"]))

    boot = SH.bootstrap(cases, 0.10, 5.0, 400, report, seed=20261209)
    paired = {}
    for _, name in report[1:]:
        d = np.asarray(boot["Ours"]["TPR"]) - np.asarray(boot[name]["TPR"])
        lo, hi = np.quantile(d, [0.025, 0.975])
        da = np.asarray(boot["Ours"]["AUC"]) - np.asarray(boot[name]["AUC"])
        la, ha = np.quantile(da, [0.025, 0.975])
        paired[name] = {"TPR_delta": float(d.mean()), "TPR_lo": float(lo), "TPR_hi": float(hi),
                        "AUC_delta": float(da.mean()), "AUC_lo": float(la), "AUC_hi": float(ha)}
        print("vs %-10s TPR %+.3f [%+.3f,%+.3f] AUC %+.3f [%+.3f,%+.3f]"
              % (name, d.mean(), lo, hi, da.mean(), la, ha))

    out = {"n_cases": len(cases), "macro": macro, "per_dataset": per_ds,
           "paired_vs_ours": paired,
           "std": {name: {k: float(np.std(boot[name][k]))
                          for k in ("TPR", "FPR", "TTW", "TDCR", "AUC", "TTW_hit")}
                   for _, name in report}}
    path = os.path.join(ROOT, "runs", "benchmark", "results_clean_ru.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
