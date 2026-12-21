#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""三臂配对比较：固定预算 / 仅预算跟踪 / 完整（预算跟踪 + LRP 边界门控）。

三个臂都在同一批 12 个案例、同一 1500 帧上，逐帧配对：

    off      预算固定 0.05，判据只有接触概率 p_hit0           （= 移除知识图谱）
    kg       预算由知识图谱跟踪，仍只看 p_hit0                （= 只保留预算支线）
    kg_lrp   预算跟踪 + 物理制动边界（LRP）门控                （= 完整）

LRP 门控的语义：图上 ego–参与者 边携带物理制动边界概率；近 W 帧里至少 K 帧越过 τ
时，即使 p_hit0≤ε 也不得判 safe —— "安全"要两条必要条件同时成立。

真值标签用同一口径的前视最近距离：未来 3 s 内 ego 与任一参与者中心距 <6 m。

产物：
    runs/kg_cases/gate_stats.json
    runs/kg_cases/gate_table.md

用法：
    python tools/analyze_lrp_gate.py
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PHASES = ("safe", "warning", "danger", "occurrence")
ARMS = (("off", os.path.join("runs", "kg_cases", "off"), "移除知识图谱"),
        ("kg", os.path.join("runs", "kg_cases", "kg"), "仅预算跟踪"),
        ("kg_lrp", os.path.join("runs", "kg_cases", "kg_lrp", "kg"), "完整框架"))


# ------------------------------------------------------------------ 数据
def load_windows(rel_root):
    out = {}
    for p in glob.glob(os.path.join(ROOT, rel_root, "*", "*", "*", "windows", "*.json")):
        r = json.load(open(p, encoding="utf-8"))
        case = p.replace("\\", "/").split("/")[-4]
        rec, ego = case.split("_")
        out[(r["dataset"], "%s_%s" % (rec, ego.lstrip("e")), int(r["frame"]))] = r
    return out


def hazard_labels():
    """未来 3 s 内 ego 与任一参与者中心距 <6 m（与报告主表同一口径）。"""
    lab = {}
    for ds in ("highD", "exiD", "inD", "rounD"):
        d = json.load(open(os.path.join(ROOT, "runs", "paper", "%s.json" % ds),
                           encoding="utf-8"))
        for c in d["cases"]:
            ego = str(c["ego"])
            tr = {str(k): {int(x[0]): (x[1], x[2]) for x in v} for k, v in c["tracks"].items()}
            kd = "r%d_%s" % (c["recording"], ego)
            for f in sorted(tr.get(ego, {})):
                best = 1e9
                for pid, t in tr.items():
                    if pid == ego:
                        continue
                    for k in range(0, 76, 2):
                        a = t.get(f + k)
                        e = tr[ego].get(f + k)
                        if a is None or e is None:
                            continue
                        best = min(best, math.hypot(a[0] - e[0], a[1] - e[1]))
                lab[(ds, kd, f)] = best
    return lab


# ------------------------------------------------------------------ 指标
def confusion(keys, lab, decide):
    """decide(key) -> 是否告警；返回漏危/误报/精度/召回/F1（百分数）。"""
    nh = sum(1 for k in keys if lab[k])
    nf = len(keys) - nh
    tp = fp = fn = 0
    for k in keys:
        a = decide(k)
        if a and lab[k]:
            tp += 1
        elif a:
            fp += 1
        elif lab[k]:
            fn += 1
    miss = 100.0 * fn / max(1, nh)
    fa = 100.0 * fp / max(1, nf)
    prec = 100.0 * tp / max(1, tp + fp)
    rec = 100.0 * tp / max(1, nh)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"n_hazard": nh, "n_safe": nf, "miss": miss, "fa": fa,
            "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--window", type=int, default=3)
    a = ap.parse_args()

    data = {name: load_windows(rel) for name, rel, _ in ARMS}
    keys = sorted(set.intersection(*[set(v) for v in data.values()]))
    lab = hazard_labels()
    keys = [k for k in keys if k in lab and lab[k] < 1e9]
    y = {k: lab[k] < 6.0 for k in keys}
    print("配对帧 %d，危险 %d（%.1f%%）" % (len(keys), sum(y.values()),
                                          100.0 * sum(y.values()) / len(keys)))

    # 门控序列：按案例内顺序滚动
    by_case = collections.defaultdict(list)
    for k in keys:
        by_case[k[:2]].append(k)
    for v in by_case.values():
        v.sort(key=lambda x: x[2])

    def lrp_seq(arm, k):
        v = by_case[k[:2]]
        i = v.index(k)
        return [((data[arm][x].get("lrp") or {}).get("physical") or {}).get("lrp_probability") or 0.0
                for x in v[max(0, i - a.window + 1):i + 1]]

    def gate(arm, k, tau=None, kk=None):
        tau = a.tau if tau is None else tau
        kk = a.k if kk is None else kk
        return sum(1 for x in lrp_seq(arm, k) if x > tau) >= kk

    def arm_decide(arm):
        return lambda k: data[arm][k]["phase"] != "safe"

    stats = {"tau": a.tau, "k": a.k, "window": a.window,
             "n_frames": len(keys), "n_hazard": sum(y.values()), "arms": {},
             "by_dataset": {}, "sweep": []}

    for name, _, label in ARMS:
        stats["arms"][name] = {"label": label, "metrics": confusion(keys, y, arm_decide(name)),
                               "phases": dict(collections.Counter(
                                   data[name][k]["phase"] for k in keys))}
        per = {}
        for ds in ("highD", "exiD", "inD", "rounD"):
            sub = [k for k in keys if k[0] == ds]
            per[ds] = confusion(sub, y, arm_decide(name))
        stats["by_dataset"][name] = per

    # 门控增量：在 kg 的基础上叠加门控（递增告警集）
    stats["gate_only"] = confusion(keys, y, lambda k: gate("kg_lrp", k))
    stats["gate_on_kg"] = confusion(
        keys, y, lambda k: data["kg"][k]["phase"] != "safe" or gate("kg_lrp", k))

    # 同一规则下扫 τ×k，给出工作点前沿
    for tau in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        for kk in (1, 2, 3):
            m = confusion(keys, y, lambda k, t=tau, K=kk: gate("kg_lrp", k, t, K)
                          or data["kg"][k]["phase"] != "safe")
            stats["sweep"].append({"tau": tau, "k": kk, **m})

    # 抖动：安全↔非安全 的相邻切换
    flick = {}
    for name, _, _ in ARMS:
        n = 0
        for v in by_case.values():
            prev = None
            for k in v:
                s = data[name][k]["phase"] == "safe"
                if prev is not None and s != prev:
                    n += 1
                prev = s
        flick[name] = n
    stats["flicker"] = flick

    out = os.path.join(ROOT, "runs", "kg_cases", "gate_stats.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=1)

    lines = ["| 判据配置 | 安全/预警/危险/发生 | 漏危 | 误报 | 精度 | F1 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name, _, label in ARMS:
        m = stats["arms"][name]["metrics"]
        ph = stats["arms"][name]["phases"]
        lines.append("| %s | %d/%d/%d/%d | %.1f%% | %.1f%% | %.1f%% | %.1f |" % (
            label, ph.get("safe", 0), ph.get("warning", 0), ph.get("danger", 0),
            ph.get("occurrence", 0), m["miss"], m["fa"], m["precision"], m["f1"]))
    with open(os.path.join(ROOT, "runs", "kg_cases", "gate_table.md"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print("\n分数据集（完整框架 vs 移除知识图谱）")
    for ds in ("highD", "exiD", "inD", "rounD"):
        o = stats["by_dataset"]["off"][ds]
        c = stats["by_dataset"]["kg_lrp"][ds]
        print("  %-6s 危险%3d  漏危 %5.1f%% → %5.1f%%   误报 %5.1f%% → %5.1f%%" % (
            ds, o["n_hazard"], o["miss"], c["miss"], o["fa"], c["fa"]))
    print("\n抖动", flick)
    print("→", out)


if __name__ == "__main__":
    sys.exit(main())
