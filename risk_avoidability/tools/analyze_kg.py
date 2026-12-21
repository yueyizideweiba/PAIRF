#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 KG 配对实验的逐窗口 JSON 拉平成一张长表，并给出分数据集统计。

配对方式：同一 (数据集, 案例, 帧号) 在两个条件下各有一条窗口记录，只是所在
目录不同（off/ 与 kg/），窗口 id 里带帧号。缺口（某一条件缺帧）直接丢弃，
保证迁移矩阵是逐帧配对的，不做插值。

产物：
    runs/kg_cases/series.csv     逐帧长表
    runs/kg_cases/stats.json     分数据集汇总（ε 分位、事件族、迁移计数）

用法：
    python tools/analyze_kg.py [--root runs/kg_cases]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict

PHASES = ("safe", "warning", "danger", "occurrence")


def load(cond_root):
    """{(dataset, case, frame): {...}}"""
    out = {}
    for p in glob.glob(os.path.join(cond_root, "*", "*", "*", "windows", "*.json")):
        r = json.load(open(p, encoding="utf-8"))
        risk = r.get("risk") or {}
        kg = risk.get("kg") or {}
        # …/<dataset>/<case>/<fp>/windows/<file>.json
        case = p.replace("\\", "/").split("/")[-4]
        key = (r["dataset"], case, int(r["frame"]))
        out[key] = {
            "phase": r.get("phase"),
            "p_hit0": risk.get("p_hit0"),
            "a_c": risk.get("a_c"),
            "a_e": risk.get("a_e"),
            # risk.epsilon 是真正送进求解器的预算；epsilon_effective 是求解器
            # 在不可行时上调后的值，两者混用会把"自适应放宽"算成 KG 的轨迹。
            "eps": risk.get("epsilon"),
            "eps_used": risk.get("epsilon_effective"),
            "eps_before": kg.get("epsilon_before"),
            "eps_after": kg.get("epsilon_after"),
            "events": int(kg.get("events") or 0),
            "families": list(kg.get("event_families") or []),
            "types": list(kg.get("event_types") or []),
        }
    return out


def quant(a, q):
    if not a:
        return None
    b = sorted(a)
    k = (len(b) - 1) * q
    i = int(k)
    j = min(i + 1, len(b) - 1)
    return b[i] + (b[j] - b[i]) * (k - i)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/kg_cases")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    base = a.root if os.path.isabs(a.root) else os.path.join(root, a.root)

    off = load(os.path.join(base, "off"))
    kg = load(os.path.join(base, "kg"))
    keys = sorted(set(off) & set(kg))
    print("off %d / kg %d / 配对 %d" % (len(off), len(kg), len(keys)))

    rows = []
    for k in keys:
        rows.append((k[0], k[1], k[2], off[k], kg[k]))

    # ---- 分数据集
    per = defaultdict(list)
    for ds, case, fr, o, g in rows:
        per[ds].append((case, fr, o, g))

    stats = {"n_frames": len(rows), "by_dataset": {}, "confusion": {},
             "events": {}, "flips": {}}
    for ds in ("highD", "exiD", "inD", "rounD"):
        rec = per.get(ds) or []
        if not rec:
            continue
        e_off = [r[2]["eps"] for r in rec if r[2]["eps"] is not None]
        e_kg = [r[3]["eps"] for r in rec if r[3]["eps"] is not None]
        ev = sum(r[3]["events"] for r in rec)
        ef = Counter(f for r in rec for f in r[3]["families"])
        et = Counter(t for r in rec for t in r[3]["types"])
        nflip = sum(1 for r in rec if r[2]["phase"] != r[3]["phase"])
        stats["by_dataset"][ds] = {
            "n": len(rec),
            "eps_off_median": quant(e_off, 0.5),
            "eps_kg_median": quant(e_kg, 0.5),
            "eps_kg_min": min(e_kg) if e_kg else None,
            "eps_kg_p05": quant(e_kg, 0.05),
            "below_base": (sum(1 for v in e_kg if v < 0.05 - 1e-9) / max(1, len(e_kg))),
            "floor": (sum(1 for v in e_kg if v <= 0.0101) / max(1, len(e_kg))),
            "event_frames": sum(1 for r in rec if r[3]["events"] > 0),
            "events": ev,
            "families": dict(ef),
            "types": dict(et),
            "flips": nflip,
        }

    mig = Counter("%s->%s" % (r[3]["phase"], r[4]["phase"]) for r in rows)
    stats["confusion"] = dict(mig)
    stats["flips"] = {k: v for k, v in mig.items() if k.split("->")[0] != k.split("->")[1]}
    stats["n_flip"] = sum(stats["flips"].values())

    # ---- 长表
    out_csv = os.path.join(base, "series.csv")
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write("dataset,case,frame,phase_off,phase_kg,eps_off,eps_kg,eps_kg_after,"
                "events,n_T1,n_T2,n_T3,n_T4,p_hit0_off,p_hit0_kg,a_c_kg,a_e_kg\n")
        for ds, case, fr, o, g in rows:
            fam = Counter(g["families"])
            f.write("%s,%s,%d,%s,%s,%.6f,%.6f,%s,%d,%d,%d,%d,%d,%s,%s,%s,%s\n" % (
                ds, case, fr, o["phase"], g["phase"], o["eps"] or 0, g["eps"] or 0,
                "" if g["eps_after"] is None else "%.6f" % g["eps_after"],
                g["events"], fam.get("T1", 0), fam.get("T2", 0), fam.get("T3", 0),
                fam.get("T4", 0), o["p_hit0"], g["p_hit0"], g["a_c"], g["a_e"]))

    allkg = [r[4]["eps"] for r in rows if r[4]["eps"] is not None]
    stats["overall"] = {
        "eps_kg_median": quant(allkg, 0.5), "eps_kg_min": min(allkg),
        "eps_kg_p05": quant(allkg, 0.05), "eps_kg_p95": quant(allkg, 0.95),
        "below_base": sum(1 for v in allkg if v < 0.05 - 1e-9) / len(allkg),
        "floor": sum(1 for v in allkg if v <= 0.0101) / len(allkg),
    }
    with open(os.path.join(base, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)

    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print("→", out_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
