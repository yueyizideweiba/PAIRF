#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""四项指标（TPR/FPR/TTW/TDCR）—— 每数据集内等误报预算校准 + 宏平均。

与上一版 `score_risk_methods.py` 的关键差别（都是被审计查出来的问题）
-----------------------------------------------------------------
1. **阈值在每个数据集内分别校准**，而不是四个数据集合并后取一个全局阈值。
   有量纲的基线（RSS 是米、随 v² 增长）在池化口径下会被高速数据集的负样本
   把阈值顶到几十米，在环岛/交叉口上**数学上不可能报警**——TPR 0.013 完全是
   口径造成的，不是判据本身的能力。宏平均（各数据集等权）再避免样本量最大的
   数据集主导结论。
2. **只用 holdout recording**（QTP 训练/标定未见过的），消除学习组件的信息泄漏。
3. **两套真值口径**：TPR/FPR 用"未来 3 s 内会发生冲突"（labels_pred），
   TTW/TDCR 用"冲突已经发生"（labels_onset）——区间起点必须是冲突真正开始的
   时刻，否则"提前量"没有意义（真值本身已经往前看了 3 s，没有提前的余地）。
4. **TTW 的回看窗口截断在上一个风险区间之后**，避免把上一区间内的真阳性报警
   当成本区间的"提前预警"（报警越密的方法越占便宜）。
5. NC Field 取 paper / decay 两个变体里**对它更有利**的那个，TTC/THW 另外报告
   "喂同一套 QTP 预测"的版本，把预测器增益与风险表征增益分开。

用法：
    python3 tools/score_holdout.py --n-boot 1000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.score_risk_methods import smooth, intervals, longest_run  # noqa: E402

MAIN = [("ours", "Ours"), ("s_ttc", "TTC"), ("s_thw", "THW"),
        ("s_rss", "RSS"), ("s_ncf", "NC Field")]
EXTRA = [("s_ttc_qtp", "TTC+QTP"), ("s_thw_qtp", "THW+QTP"),
         ("s_ncf_decay", "NC Field (decay)")]
ALL = MAIN + EXTRA
DATASETS = ("highD", "exiD", "inD", "rounD")


def _load_labels(patterns):
    out = {}
    for pat in patterns:
        for p in sorted(glob.glob(pat if os.path.isabs(pat)
                                  else os.path.join(ROOT, pat))):
            for ds, cases in json.load(open(p, encoding="utf-8")).items():
                out.setdefault(ds, {}).update(cases)
    return out


def load(frames_glob, lab_pred_glob, lab_onset_glob, close, min_len):
    lp = _load_labels(lab_pred_glob)
    lo = _load_labels(lab_onset_glob)
    cases, seen = [], set()
    for pat in frames_glob:
        for p in sorted(glob.glob(pat if os.path.isabs(pat)
                                  else os.path.join(ROOT, pat))):
            try:
                doc = json.load(open(p, encoding="utf-8"))
            except Exception:      # 半截 JSON（被 timeout 打断）
                continue
            for c in doc["cases"]:
                k = (c["dataset"], c["recording"], c["ego"], c["start"])
                if k in seen:
                    continue
                seen.add(k)
                cases.append(c)
    out = []
    for c in cases:
        key = "r%d_%d" % (c["recording"], c["ego"])
        a = lp.get(c["dataset"], {}).get(key)
        b = lo.get(c["dataset"], {}).get(key)
        if not a or not b or not c["rows"]:
            continue
        rows = [r for r in c["rows"]
                if str(r["frame"]) in a and str(r["frame"]) in b]
        if len(rows) < 10:
            continue
        y_pred = smooth([int(a[str(r["frame"])]["haz"]) for r in rows],
                        close=close, min_len=min_len)
        y_onset = smooth([int(b[str(r["frame"])]["haz"]) for r in rows],
                         close=close, min_len=min_len)
        sc = {}
        for m, _ in ALL:
            sc[m] = np.asarray([float(r.get(m, 0.0)) for r in rows])
        out.append({"dataset": c["dataset"], "recording": c["recording"],
                    "ego": c["ego"], "behavior": c.get("behavior"),
                    "fps": float(c.get("fps") or 25.0),
                    "stride": int(c.get("stride") or 2),
                    "y": y_pred, "y_onset": y_onset, "scores": sc})
    return out


def pick_threshold(cases, m, budget):
    """使"非风险帧误报率 ≤ budget"的最小阈值，在实际取值上搜索。"""
    neg = [c["scores"][m][c["y"] == 0] for c in cases if (c["y"] == 0).any()]
    if not neg:
        return np.inf
    neg = np.concatenate(neg)
    vals = np.unique(neg)
    cand = np.concatenate([[-np.inf], (vals[:-1] + vals[1:]) / 2.0,
                           [vals[-1], np.nextafter(vals[-1], np.inf)]])
    n = len(neg)
    for t in cand:
        if float((neg >= t).sum()) / n <= budget:
            return float(t)
    return float(cand[-1])


def auc_of(cases, m):
    s = np.concatenate([c["scores"][m] for c in cases])
    y = np.concatenate([c["y"] for c in cases]).astype(bool)
    if y.all() or not y.any():
        return float("nan")
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s), float)
    r[o] = np.arange(1, len(s) + 1)
    # 并列取平均秩，否则大量相同分数会把 AUC 算偏
    sv = s[o]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def metrics_one_ds(cases, m, thr, lookback_s):
    """单个数据集内的四项指标。TPR/FPR 用预测口径，TTW/TDCR 用冲突发生口径。"""
    tp = fp = fn = tn = 0
    ttws, tdcrs, hits = [], [], []
    for c in cases:
        a = c["scores"][m] >= thr
        y = c["y"].astype(bool)
        tp += int((a & y).sum())
        fn += int((~a & y).sum())
        fp += int((a & ~y).sum())
        tn += int((~a & ~y).sum())
        dt = c["stride"] / c["fps"]
        lb = max(1, int(round(lookback_s / dt)))
        ivs = intervals(c["y_onset"])
        for idx, (s, e) in enumerate(ivs):
            seg = a[s:e + 1]
            tdcrs.append(longest_run(seg) / max(1, e - s + 1))
            # 回看窗口截断在上一个风险区间结束之后：否则上一区间里的真阳性
            # 报警会被当成本区间的"提前预警"，报警越密的方法越占便宜。
            lo = max(0, s - lb)
            if idx > 0:
                lo = max(lo, ivs[idx - 1][1] + 1)
            pre = a[lo:s]
            if len(pre) and pre.any():
                ttws.append((len(pre) - int(np.argmax(pre))) * dt)
                hits.append(1.0)
            else:
                ttws.append(0.0)
                hits.append(0.0)
    hit = float(np.mean(hits)) if hits else 0.0
    cond = [t for t in ttws if t > 0]
    return {"TPR": tp / max(1, tp + fn), "FPR": fp / max(1, fp + tn),
            # TTW：所有区间的平均提前量（未提前预警的区间记 0）。这是主口径，
            # 因为它同时惩罚"不报警"和"报得晚"。
            "TTW": float(np.mean(ttws)) if ttws else 0.0,
            # TTW_cond：**只在成功提前预警的区间上**取平均，对应 RiskNet 原文的
            # 口径。单看它会严重误导：一个几乎不报警、但偶尔早报的判据能拿到很
            # 高的 TTW_cond（实测 RSS 只覆盖 27% 的区间却有 3.18 s）。因此必须与
            # 覆盖率 TTW_hit 一起读。
            "TTW_cond": float(np.mean(cond)) if cond else 0.0,
            "TTW_hit": hit,
            "TDCR": float(np.mean(tdcrs)) if tdcrs else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "n_intervals": len(tdcrs)}


def evaluate(cases, budget, lookback_s, methods=ALL):
    """每数据集内校准 → per-dataset 指标 → 宏平均。"""
    per_ds, macro = {}, {}
    by = {}
    for c in cases:
        by.setdefault(c["dataset"], []).append(c)
    usable = [ds for ds in DATASETS
              if ds in by and any((c["y"] == 1).any() for c in by[ds])
              and any((c["y_onset"] == 1).any() for c in by[ds])]
    for m, name in methods:
        rows = {}
        for ds in usable:
            thr = pick_threshold(by[ds], m, budget)
            r = metrics_one_ds(by[ds], m, thr, lookback_s)
            r["threshold"] = thr
            r["AUC"] = auc_of(by[ds], m)
            rows[ds] = r
        per_ds[name] = rows
        macro[name] = {k: float(np.mean([rows[d][k] for d in usable]))
                       for k in ("TPR", "FPR", "TTW", "TTW_cond", "TTW_hit",
                                 "TDCR", "AUC")}
    return per_ds, macro, usable


def bootstrap(cases, budget, lookback_s, n_boot, methods, seed=20261209):
    """按 (dataset, recording) 分组重采样；每次重采样内重新做每数据集校准。"""
    groups = {}
    for c in cases:
        groups.setdefault((c["dataset"], c["recording"]), []).append(c)
    keys = list(groups)
    rng = np.random.default_rng(seed)
    acc = {n: {k: [] for k in ("TPR", "FPR", "TTW", "TTW_cond", "TTW_hit",
                               "TDCR", "AUC")} for _, n in methods}
    for _ in range(n_boot):
        sub = [c for i in rng.integers(len(keys), size=len(keys))
               for c in groups[keys[i]]]
        try:
            _, macro, usable = evaluate(sub, budget, lookback_s, methods)
        except Exception:      # noqa: BLE001
            continue
        if not usable:
            continue
        for _, n in methods:
            for k in acc[n]:
                acc[n][k].append(macro[n][k])
    return acc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", default=["runs/benchmark/hpool/*.json"])
    ap.add_argument("--labels-pred", nargs="+",
                    default=["runs/benchmark/labels_pred/*.json"])
    ap.add_argument("--labels-onset", nargs="+",
                    default=["runs/benchmark/labels_onset/*.json"])
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--close", type=int, default=3)
    ap.add_argument("--min-len", type=int, default=3)
    ap.add_argument("--lookback", type=float, default=5.0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="runs/benchmark/results_holdout.json")
    a = ap.parse_args()

    cases = load(a.frames, a.labels_pred, a.labels_onset, a.close, a.min_len)
    if not cases:
        print("没有可用案例")
        return 1

    print("案例 %d，帧 %d" % (len(cases), sum(len(c["y"]) for c in cases)))
    for ds in DATASETS:
        sub = [c for c in cases if c["dataset"] == ds]
        if not sub:
            continue
        n = sum(len(c["y"]) for c in sub)
        p = sum(int(c["y"].sum()) for c in sub)
        po = sum(int(c["y_onset"].sum()) for c in sub)
        iv = sum(len(intervals(c["y_onset"])) for c in sub)
        print("  %-6s 案例 %3d 录像 %2d  帧 %5d  风险帧(预测口径) %4d (%.1f%%)  "
              "冲突帧 %4d  区间 %3d"
              % (ds, len(sub), len({c["recording"] for c in sub}), n, p,
                 100.0 * p / max(1, n), po, iv))

    # NC Field 取两个变体里对它更有利的那个（按宏平均 AUC）
    _, macro_probe, _ = evaluate(cases, a.budget, a.lookback,
                                 [("s_ncf", "NC Field"),
                                  ("s_ncf_decay", "NC Field (decay)")])
    ncf_key = ("s_ncf" if macro_probe["NC Field"]["AUC"]
               >= macro_probe["NC Field (decay)"]["AUC"] else "s_ncf_decay")
    print("\nNC Field 变体：paper AUC %.3f / decay AUC %.3f → 采用 %s"
          % (macro_probe["NC Field"]["AUC"],
             macro_probe["NC Field (decay)"]["AUC"], ncf_key))
    main_m = [(m if m != "s_ncf" else ncf_key, n) for m, n in MAIN]
    report_m = main_m + [("s_ttc_qtp", "TTC+QTP"), ("s_thw_qtp", "THW+QTP")]

    per_ds, macro, usable = evaluate(cases, a.budget, a.lookback, report_m)
    boot = bootstrap(cases, a.budget, a.lookback, a.n_boot, report_m)

    print("\n参与宏平均的数据集：%s" % "、".join(usable))
    print("\n== 宏平均（每数据集内 %.0f%% 误报预算校准，各数据集等权）"
          % (100 * a.budget))
    print("%-18s %-15s %-15s %-15s %-15s %6s %7s %8s"
          % ("方法", "TPR", "FPR", "TTW (s)", "TDCR", "AUC", "预警覆盖", "TTW|命中"))
    for _, n in report_m:
        s = {k: float(np.std(boot[n][k])) for k in ("TPR", "FPR", "TTW", "TDCR")}
        print("%-18s %5.3f ± %-7.3f %5.3f ± %-7.3f %5.3f ± %-7.3f %5.3f ± %-7.3f %6.3f %7.3f %8.2f"
              % (n, macro[n]["TPR"], s["TPR"], macro[n]["FPR"], s["FPR"],
                 macro[n]["TTW"], s["TTW"], macro[n]["TDCR"], s["TDCR"],
                 macro[n]["AUC"], macro[n]["TTW_hit"], macro[n]["TTW_cond"]))

    print("\n== 分数据集 AUC")
    print("%-18s %s" % ("方法", "  ".join("%-7s" % d for d in usable)))
    for _, n in report_m:
        print("%-18s %s" % (n, "  ".join("%-7.3f" % per_ds[n][d]["AUC"]
                                         for d in usable)))
    print("\n== 分数据集 TPR（同预算）")
    print("%-18s %s" % ("方法", "  ".join("%-7s" % d for d in usable)))
    for _, n in report_m:
        print("%-18s %s" % (n, "  ".join("%-7.3f" % per_ds[n][d]["TPR"]
                                         for d in usable)))

    paired = {}
    for _, n in report_m[1:]:
        paired[n] = {}
        for k in ("TPR", "FPR", "TTW", "TTW_cond", "TTW_hit", "TDCR", "AUC"):
            d = np.asarray(boot["Ours"][k]) - np.asarray(boot[n][k])
            if len(d) == 0:
                continue
            lo, hi = np.quantile(d, [0.025, 0.975])
            paired[n][k] = {"delta": float(d.mean()), "lo": float(lo),
                            "hi": float(hi), "sig": bool(lo > 0 or hi < 0)}
    print("\n== 配对差（本方法 − 对照），95%% bootstrap 区间，* 显著")
    for n, d in paired.items():
        bits = ["%s %+.3f [%+.3f,%+.3f]%s" % (k, v["delta"], v["lo"], v["hi"],
                                              "*" if v["sig"] else " ")
                for k, v in d.items()
                if k in ("TPR", "TTW", "TTW_hit", "TDCR", "AUC")]
        print("  vs %-16s %s" % (n, "  ".join(bits)))

    res = {"n_cases": len(cases), "budget": a.budget, "lookback_s": a.lookback,
           "close": a.close, "min_len": a.min_len, "datasets": usable,
           "ncf_variant": ncf_key, "macro": macro, "per_dataset": per_ds,
           "paired": paired,
           "std": {n: {k: float(np.std(boot[n][k]))
                       for k in ("TPR", "FPR", "TTW", "TTW_cond", "TTW_hit",
                                 "TDCR", "AUC")}
                   for _, n in report_m}}
    p = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n→", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
