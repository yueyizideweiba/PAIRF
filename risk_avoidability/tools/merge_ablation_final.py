#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合并最终消融结果：v3 跑五个含门控的变体，v2 跑去掉门控的那一行。

两次运行用的是同一组帧与同一个标签文件（逐案例正例数完全一致，
仅 inD r3_30 的门控使漏危数变化），因此可以按原始计数池化到同一张表。

产物：runs/ablation/ablation_full.json
"""
from __future__ import annotations

import collections
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from ablation_full import VARIANTS, entropy  # noqa: E402

ORDER = [n for n, _ in VARIANTS]


def load(paths):
    out = []
    for p in paths:
        for f in sorted(glob.glob(p)):
            out.append(json.load(open(f, encoding="utf-8"))["per_case"][0])
    return out


def main() -> int:
    v3 = load([os.path.join(ROOT, "runs/ablation_v3/full_*.json")])
    v2 = load([os.path.join(ROOT, "runs/ablation_v2/full_*.json")])
    assert len(v3) == len(v2), (len(v3), len(v2))
    keep = "Full − boundary gate"
    per_case = []
    for a, b in zip(v3, v2):
        assert (a["dataset"], a["case"]) == (b["dataset"], b["case"])
        a["variants"][keep] = b["variants"][keep]
        per_case.append(a)

    acc = collections.defaultdict(lambda: {"phases": collections.Counter(), "n": 0,
                                           "tp": 0, "fp": 0, "fn": 0, "tn": 0,
                                           "phit": 0.0, "ae": 0.0})
    by_ds = collections.defaultdict(lambda: collections.defaultdict(
        lambda: {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}))
    for c in per_case:
        for name, v in c["variants"].items():
            if v.get("n", 0) <= 0:
                continue
            x = acc[name]
            x["n"] += v["n"]
            for k, cnt in v["phases"].items():
                x["phases"][k] += int(cnt)
            x["tp"] += int(v["tp"]); x["fp"] += int(v["fp"])
            x["fn"] += int(v["fn"]); x["tn"] += int(v["tn"])
            x["phit"] += float(v.get("mean_p_hit0") or 0.0) * v["n"]
            x["ae"] += float(v.get("mean_a_e") or 0.0) * v["n"]
            y = by_ds[c["dataset"]][name]
            y["n"] += v["n"]; y["tp"] += int(v["tp"]); y["fp"] += int(v["fp"])
            y["fn"] += int(v["fn"]); y["tn"] += int(v["tn"])

    def m(x):
        tp, fp, fn, tn = x["tp"], x["fp"], x["fn"], x["tn"]
        prec = 100.0 * tp / max(1, tp + fp)
        rec = 100.0 * tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {"miss": round(100.0 - rec, 2), "fa": round(100.0 * fp / max(1, fp + tn), 2),
                "recall": round(rec, 2), "precision": round(prec, 2),
                "f1": round(f1, 2), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "positives": tp + fn, "negatives": fp + tn}

    total = {}
    for name in ORDER:
        x = acc.get(name)
        if not x or not x["n"]:
            continue
        total[name] = {"n": x["n"], "phases": dict(x["phases"]),
                       "phase_entropy": round(entropy(x["phases"]), 4),
                       "n_phases": len([k for k, v in x["phases"].items() if v > 0]),
                       "mean_p_hit0": round(x["phit"] / x["n"], 4),
                       "mean_a_e": round(x["ae"] / x["n"], 4), **m(x)}
    per_ds = {ds: {name: {"n": y["n"], **m(y)} for name, y in d.items()}
              for ds, d in by_ds.items()}
    doc = {"per_case": per_case, "variants": total, "per_dataset": per_ds,
           "note": "v3 五变体 + v2 去门控行，按原始计数池化；复合冲突标签"}
    out = os.path.join(ROOT, "runs/ablation/ablation_full.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(doc, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("%-24s %5s %3s %6s %6s %6s %6s %6s %6s" % ("variant", "n", "ph", "ent", "miss", "fa", "rec", "prec", "F1"))
    for name in ORDER:
        v = total.get(name)
        if v:
            print("%-24s %5d %3d %6.3f %6.1f %6.1f %6.1f %6.1f %6.1f  %s"
                  % (name, v["n"], v["n_phases"], v["phase_entropy"], v["miss"], v["fa"],
                     v["recall"], v["precision"], v["f1"],
                     "/".join(str(v["phases"].get(k, 0)) for k in ("safe", "warning", "danger", "occurrence"))))
    print("→", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
