#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把消融结果按修正后的复合标签重算。

修正内容（见 `labels_compound.py`）：highD 的对向车道各自按自己的行驶方向
定义 x 轴，两套坐标不连通，对向车在 ego 坐标系里会落在正前方并以 ~76 m/s
的虚假接近速度触发 DRAC 判据。修正后 highD r2_404 的 25 帧由冲突改为非冲突，
其余 11 个案例的 1475 帧标签不变。

因此不需要重跑求解器：对每个变体，把 r2_404 上的 tp 全部并入 fp（原本被
判为危险的帧上，凡报警的都成了误报），fn 全部并入 tn（原本漏掉的都成了正确
的静默），然后按原始计数重新池化。
"""
from __future__ import annotations

import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from ablation_full import VARIANTS, entropy  # noqa: E402

ORDER = [n for n, _ in VARIANTS]
CHANGED = ("highD", "r2_404")


def main() -> int:
    doc = json.load(open(os.path.join(ROOT, "runs/ablation/ablation_full.json"),
                         encoding="utf-8"))
    per_case = doc["per_case"]
    hit = 0
    for c in per_case:
        if (c["dataset"], c["case"]) != CHANGED:
            continue
        for name, v in c["variants"].items():
            tp, fn = int(v["tp"]), int(v["fn"])
            v["fp"] = int(v["fp"]) + tp
            v["tn"] = int(v["tn"]) + fn
            v["tp"] = v["fn"] = 0
            v["recall"] = 0.0
            v["precision"] = 0.0
            v["f1"] = 0.0
            v["miss"] = 100.0
            v["fa"] = round(100.0 * v["fp"] / max(1, v["fp"] + v["tn"]), 2)
        hit += 1
    assert hit == 1, "未找到 highD r2_404"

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
    doc["variants"] = total
    doc["per_dataset"] = {ds: {name: {"n": y["n"], **m(y)} for name, y in d.items()}
                          for ds, d in by_ds.items()}
    doc["note"] = ("复合标签修正后按原始计数池化（highD r2_404 的 25 帧由冲突改为"
                   "非冲突）；样本量 1499 帧。")

    print("%-24s %5s %3s %6s %6s %6s %6s %6s  %s"
          % ("variant", "n", "ph", "ent", "miss", "fa", "rec", "prec", "F1"))
    for name in ORDER:
        v = total.get(name)
        if v:
            print("%-24s %5d %3d %6.3f %6.1f %6.1f %6.1f %6.1f %6.1f  %s"
                  % (name, v["n"], v["n_phases"], v["phase_entropy"], v["miss"],
                     v["fa"], v["recall"], v["precision"], v["f1"],
                     "/".join(str(v["phases"].get(k, 0))
                              for k in ("safe", "warning", "danger", "occurrence"))))
    json.dump(doc, open(os.path.join(ROOT, "runs/ablation/ablation_full.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
