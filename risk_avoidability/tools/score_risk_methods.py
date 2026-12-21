#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""四项指标（TPR / FPR / TTW / TDCR）的计算与显著性检验。

输入：`tools/benchmark_risk_methods.py` 的逐帧分数 + `tools/labels_compound.py`
      的复合冲突标签。

真值区间的构造
--------------
逐帧标签 haz∈{0,1} 先做形态学平滑，再连成区间：
  1. 闭运算：填补长度 ≤ `--close` 帧的空洞（标注抖动不应把一段冲突切成两段）；
  2. 开运算：删掉长度 < `--min-len` 帧的孤立段（单帧跳变不是"风险机动"）。
每个连通段 [t_on, t_off] 即一个风险区间，t_on 就是 RiskNet 所说的"风险机动的
实际开始时刻"。

四项指标
--------
TPR  = 区间内被判警的帧数 / 区间内总帧数
FPR  = 区间外被判警的帧数 / 区间外总帧数
TTW  = 区间开始时刻 − 该区间的首次报警时刻（秒，取**区间开始前 L 秒内**的首次
       报警；L=`--lookback`）。越大越早报警。
       注意：RiskNet 原文 TTW 越大越好（它把 1.57 s 说成 "leads with the lowest
       TTW" 是原文笔误，其表内 RiskNet 的 TTW 恰是最大值），这里统一按"提前量，
       越大越好"解释，并在报告里写明口径。
       若区间开始前 L 秒内没有任何报警，该区间记 TTW=0（没有预警能力），而不是
       丢弃——丢弃会让漏报最多的方法反而拿到最好看的 TTW。
TDCR = 区间内被判警帧的**最长连续段**长度 / 区间长度。度量检测的连续性，比单纯
       的覆盖率更能反映"报警是否稳定"（覆盖率等于 TPR，会和第一项重复）。

阈值口径
--------
`--mode budget`（默认）：每个方法的阈值取"使区间外误报率恰好 ≤ 预算"的最小阈值，
即所有方法在**同一 FPR 预算**下比较 TPR/TTW/TDCR。这是最严格的公平口径。
`--mode fixed`：用文献常用固定阈值（TTC<2 s、THW<1 s、RSS 余量<0、NC Field 超
其在该数据上的 90 分位、本方法用相态≠safe）。

置信区间与显著性
----------------
按 (dataset, recording) 分组做 1000 次 bootstrap 重采样（分组而非逐帧，避免同
一段轨迹内部的强相关把区间压得过窄），报告均值 ± 标准差，以及本方法与每个基线
的配对差值的 95% 分位区间；区间不含 0 即显著。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

METHODS = [("ours", "Ours"), ("s_ttc", "TTC"), ("s_thw", "THW"),
           ("s_rss", "RSS"), ("s_ncf", "NC Field")]

FIXED = {"s_ttc": 1.0 / 2.0, "s_thw": 1.0 / 1.0, "s_rss": 0.0}


# ----------------------------------------------------------- 区间构造

def smooth(flags: Sequence[int], close: int, min_len: int) -> np.ndarray:
    f = np.asarray(flags, dtype=int).copy()
    n = len(f)
    # 闭：填空洞
    i = 0
    while i < n:
        if f[i] == 0:
            j = i
            while j < n and f[j] == 0:
                j += 1
            if 0 < i and j < n and (j - i) <= close:
                f[i:j] = 1
            i = j
        else:
            i += 1
    # 开：删短段
    i = 0
    while i < n:
        if f[i] == 1:
            j = i
            while j < n and f[j] == 1:
                j += 1
            if (j - i) < min_len:
                f[i:j] = 0
            i = j
        else:
            i += 1
    return f


def intervals(flags: np.ndarray) -> List[tuple]:
    out, i, n = [], 0, len(flags)
    while i < n:
        if flags[i] == 1:
            j = i
            while j < n and flags[j] == 1:
                j += 1
            out.append((i, j - 1))
            i = j
        else:
            i += 1
    return out


def longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


# ----------------------------------------------------------- 数据装载

def load(frames_glob, labels_glob, close, min_len):
    labels = {}
    for pat in labels_glob:
        for p in sorted(glob.glob(pat if os.path.isabs(pat)
                                  else os.path.join(ROOT, pat))):
            d = json.load(open(p, encoding="utf-8"))
            for ds, cases in d.items():
                labels.setdefault(ds, {}).update(cases)
    cases = []
    seen = set()
    for pat in frames_glob:
        for p in sorted(glob.glob(pat if os.path.isabs(pat)
                                  else os.path.join(ROOT, pat))):
            d = json.load(open(p, encoding="utf-8"))
            for c in d["cases"]:
                k = (c["dataset"], c["recording"], c["ego"], c["start"])
                if k in seen:
                    continue
                seen.add(k)
                cases.append(c)

    out = []
    for c in cases:
        key = "r%d_%d" % (c["recording"], c["ego"])
        lab = labels.get(c["dataset"], {}).get(key)
        if not lab or not c["rows"]:
            continue
        rows = [r for r in c["rows"] if str(r["frame"]) in lab]
        if len(rows) < 10:
            continue
        y = smooth([int(lab[str(r["frame"])]["haz"]) for r in rows],
                   close=close, min_len=min_len)
        out.append({
            "dataset": c["dataset"], "recording": c["recording"],
            "ego": c["ego"], "behavior": c.get("behavior"),
            "fps": float(c.get("fps") or 25.0), "stride": int(c.get("stride") or 2),
            "frames": [int(r["frame"]) for r in rows],
            "y": y,
            "scores": {m: np.asarray([float(r[m]) for r in rows])
                       for m, _ in METHODS},
            "phase": [r["phase"] for r in rows],
        })
    return out


# ----------------------------------------------------------- 阈值与指标

def pick_threshold(cases, m, budget):
    """使"区间外误报率 ≤ budget"的最小阈值（最小阈值 ⇒ 在该预算下召回最高）。

    必须在**实际取值**上搜索而不是取分位数：TTC/THW/NC Field 的分数在大多数帧
    上恰好等于 0（无目标 / 无接触），分位数会落在 0 上，而判警用 `score >= 0`
    会把所有帧都判成报警（FPR=1），基线被人为地"刷到" TPR=1。
    """
    neg = np.concatenate([c["scores"][m][c["y"] == 0] for c in cases
                          if (c["y"] == 0).any()])
    if len(neg) == 0:
        return -np.inf
    vals = np.unique(neg)
    # 候选阈值取相邻取值的中点 + 略高于最大值，保证 `>=` 判警时 FPR 严格可控
    cand = np.concatenate([[-np.inf], (vals[:-1] + vals[1:]) / 2.0,
                           [vals[-1], np.nextafter(vals[-1], np.inf)]])
    n = len(neg)
    best = cand[-1]
    for t in cand:
        if float((neg >= t).sum()) / n <= budget:
            best = float(t)
            break
    return float(best)


def fixed_threshold(cases, m):
    if m in FIXED:
        return FIXED[m]
    if m == "s_ncf":
        allv = np.concatenate([c["scores"][m] for c in cases])
        return float(np.quantile(allv, 0.90))
    return None   # ours 用相态≠safe


def alerts_of(c, m, thr, mode):
    if mode == "fixed" and m == "ours":
        return np.asarray([p != "safe" for p in c["phase"]], dtype=bool)
    return c["scores"][m] >= thr


def metrics(cases, m, thr, mode, lookback_s):
    tp = fp = fn = tn = 0
    ttws, tdcrs = [], []
    for c in cases:
        a = alerts_of(c, m, thr, mode)
        y = c["y"].astype(bool)
        tp += int((a & y).sum())
        fn += int((~a & y).sum())
        fp += int((a & ~y).sum())
        tn += int((~a & ~y).sum())
        dt = c["stride"] / c["fps"]
        lb = max(1, int(round(lookback_s / dt)))
        for s, e in intervals(c["y"]):
            seg = a[s:e + 1]
            tdcrs.append(longest_run(seg) / max(1, e - s + 1))
            pre = a[max(0, s - lb):s]
            if len(pre) and pre.any():
                first = int(np.argmax(pre))          # pre 内首次报警
                ttws.append((len(pre) - first) * dt)
            elif len(seg) and seg[0]:
                ttws.append(0.0)                      # 区间开始当帧才报
            else:
                ttws.append(0.0)                      # 完全没有提前预警
    return {
        "TPR": tp / max(1, tp + fn),
        "FPR": fp / max(1, fp + tn),
        "TTW": float(np.mean(ttws)) if ttws else 0.0,
        "TDCR": float(np.mean(tdcrs)) if tdcrs else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n_intervals": len(tdcrs),
    }


def roc(cases, m, n=200):
    s = np.concatenate([c["scores"][m] for c in cases])
    y = np.concatenate([c["y"] for c in cases]).astype(bool)
    qs = np.unique(np.quantile(s, np.linspace(0, 1, n)))
    pts = [(1.0, 1.0)]
    for t in qs:
        a = s >= t
        pts.append((float((a & ~y).sum()) / max(1, int((~y).sum())),
                    float((a & y).sum()) / max(1, int(y.sum()))))
    pts.append((0.0, 0.0))
    pts = sorted(set(pts))
    x = np.asarray([p[0] for p in pts])
    yy = np.asarray([p[1] for p in pts])
    return x, yy, float(np.trapezoid(yy, x))


# ----------------------------------------------------------- bootstrap

def bootstrap(cases, budget, mode, lookback_s, n_boot, seed=20261208):
    groups = {}
    for c in cases:
        groups.setdefault((c["dataset"], c["recording"]), []).append(c)
    keys = list(groups)
    rng = np.random.default_rng(seed)
    acc = {m: {k: [] for k in ("TPR", "FPR", "TTW", "TDCR")} for m, _ in METHODS}
    for _ in range(n_boot):
        pick = [groups[keys[i]] for i in rng.integers(len(keys), size=len(keys))]
        sub = [c for g in pick for c in g]
        if not any((c["y"] == 1).any() for c in sub):
            continue
        for m, _ in METHODS:
            thr = (pick_threshold(sub, m, budget) if mode == "budget"
                   else fixed_threshold(sub, m))
            r = metrics(sub, m, thr, mode, lookback_s)
            for k in acc[m]:
                acc[m][k].append(r[k])
    return acc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", default=["runs/benchmark/frames_*.json"])
    ap.add_argument("--labels", nargs="+", default=["runs/benchmark/labels_*.json"])
    ap.add_argument("--mode", choices=("budget", "fixed"), default="budget")
    ap.add_argument("--budget", type=float, default=0.10, help="FPR 预算")
    ap.add_argument("--close", type=int, default=3, help="闭运算：填补 ≤N 帧空洞")
    ap.add_argument("--min-len", type=int, default=3, help="开运算：删 <N 帧短段")
    ap.add_argument("--lookback", type=float, default=5.0, help="TTW 回看窗口（秒）")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="runs/benchmark/results.json")
    a = ap.parse_args()

    cases = load(a.frames, a.labels, a.close, a.min_len)
    if not cases:
        print("没有可用案例：检查 --frames / --labels 路径")
        return 1
    nf = sum(len(c["y"]) for c in cases)
    npos = sum(int(c["y"].sum()) for c in cases)
    niv = sum(len(intervals(c["y"])) for c in cases)
    by_ds = {}
    for c in cases:
        d = by_ds.setdefault(c["dataset"], [0, 0, 0])
        d[0] += 1
        d[1] += len(c["y"])
        d[2] += int(c["y"].sum())
    print("案例 %d，帧 %d，风险帧 %d（%.1f%%），风险区间 %d"
          % (len(cases), nf, npos, 100.0 * npos / nf, niv))
    for ds, (nc, n, p) in sorted(by_ds.items()):
        print("  %-6s 案例 %2d  帧 %4d  风险帧 %4d (%.1f%%)"
              % (ds, nc, n, p, 100.0 * p / max(1, n)))

    res = {"n_cases": len(cases), "n_frames": nf, "n_pos": npos,
           "n_intervals": niv, "mode": a.mode, "budget": a.budget,
           "close": a.close, "min_len": a.min_len, "lookback_s": a.lookback,
           "by_dataset": {k: {"cases": v[0], "frames": v[1], "pos": v[2]}
                          for k, v in by_ds.items()},
           "methods": {}}

    point = {}
    for m, name in METHODS:
        thr = (pick_threshold(cases, m, a.budget) if a.mode == "budget"
               else fixed_threshold(cases, m))
        r = metrics(cases, m, thr, a.mode, a.lookback)
        _, _, auc = roc(cases, m)
        r["threshold"] = None if thr is None else float(thr)
        r["AUC"] = auc
        point[m] = r
        res["methods"][name] = r

    boot = bootstrap(cases, a.budget, a.mode, a.lookback, a.n_boot)
    for m, name in METHODS:
        for k in ("TPR", "FPR", "TTW", "TDCR"):
            v = np.asarray(boot[m][k])
            res["methods"][name][k + "_std"] = float(v.std())
    # 配对差（本方法 − 基线）的 95% 区间
    res["paired"] = {}
    for m, name in METHODS[1:]:
        res["paired"][name] = {}
        for k in ("TPR", "FPR", "TTW", "TDCR"):
            d = np.asarray(boot["ours"][k]) - np.asarray(boot[m][k])
            lo, hi = np.quantile(d, [0.025, 0.975])
            res["paired"][name][k] = {"delta": float(d.mean()),
                                      "lo": float(lo), "hi": float(hi),
                                      "sig": bool(lo > 0 or hi < 0)}

    print("\n%-10s %-16s %-16s %-16s %-16s %6s" %
          ("方法", "TPR", "FPR", "TTW (s)", "TDCR", "AUC"))
    for m, name in METHODS:
        r = res["methods"][name]
        print("%-10s %6.3f ± %-7.3f %6.3f ± %-7.3f %6.3f ± %-7.3f %6.3f ± %-7.3f %6.3f"
              % (name, r["TPR"], r["TPR_std"], r["FPR"], r["FPR_std"],
                 r["TTW"], r["TTW_std"], r["TDCR"], r["TDCR_std"], r["AUC"]))

    print("\n配对差（本方法 − 基线），95% bootstrap 区间，* 表示显著：")
    for name, d in res["paired"].items():
        bits = []
        for k in ("TPR", "FPR", "TTW", "TDCR"):
            x = d[k]
            bits.append("%s %+.3f [%+.3f,%+.3f]%s"
                        % (k, x["delta"], x["lo"], x["hi"], "*" if x["sig"] else " "))
        print("  vs %-9s %s" % (name, "  ".join(bits)))

    out = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n→", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
