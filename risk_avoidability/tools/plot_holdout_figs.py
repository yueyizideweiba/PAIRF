#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""holdout 对比实验配图：ROC（分数据集）、四指标宏平均、代表性案例时域曲线。

中英双版。用法：
    python3 tools/plot_holdout_figs.py --lang zh
    python3 tools/plot_holdout_figs.py --lang en
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.viz import style as S, i18n  # noqa: E402
from tools.plot_scenario_figs import tr_behavior  # noqa: E402
from tools.score_holdout import (load, pick_threshold, intervals,  # noqa: E402
                                 DATASETS)

# numpy 2.0 把 trapz 改名为 trapezoid；评估环境里 numpy 1.26 仍只有旧名
trapz = getattr(np, "trapezoid", None) or np.trapz

COLOR = {"Ours": S.ACCENT, "TTC": S.ACCENT2, "THW": S.ACCENT3,
         "RSS": S.ACCENT4, "NC Field": "#6a4c93", "TTC+QTP": "#8a8f98"}
STYLE = {"Ours": "-", "TTC": "--", "THW": "-.", "RSS": ":",
         "NC Field": (0, (3, 1, 1, 1)), "TTC+QTP": (0, (5, 2))}
ZH = {"Ours": "本方法", "NC Field": "NC Field", "TTC+QTP": "TTC+QTP 预测"}


def label(n):
    return i18n.T(n, ZH.get(n, n))


def roc_xy(cases, m):
    s = np.concatenate([c["scores"][m] for c in cases])
    y = np.concatenate([c["y"] for c in cases]).astype(bool)
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    tpr = np.concatenate([[0.0], tp / max(1, tp[-1])])
    fpr = np.concatenate([[0.0], fp / max(1, fp[-1])])
    return fpr, tpr


def fig_roc(cases, keys, out):
    """四个数据集各一张 ROC：池化成一张会掩盖"方法在哪类场景上强"。"""
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.0), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        sub = [c for c in cases if c["dataset"] == ds]
        if not sub or not any((c["y"] == 1).any() for c in sub):
            ax.set_visible(False)
            continue
        for m, name in keys:
            x, y = roc_xy(sub, m)
            auc = float(trapz(y, x))
            ax.plot(x, y, ls=STYLE[name], color=COLOR[name],
                    lw=1.7 if name == "Ours" else 1.0,
                    label="%s %.3f" % (label(name), auc))
        ax.plot([0, 1], [0, 1], color=S.GRID, lw=0.8, zorder=0)
        ax.axvline(0.10, color=S.MUTED, lw=0.7, ls=":", zorder=0)
        ax.set_title(ds, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel(i18n.T("FPR", "误报率 FPR"))
        ax.legend(loc="lower right", frameon=False, fontsize=6.9,
                  handlelength=2.2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel(i18n.T("TPR", "检出率 TPR"))
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig("%s.%s" % (out, ext), dpi=300, facecolor="white")
    plt.close(fig)


def fig_metrics(res, names, out):
    keys = ["TPR", "FPR", "TTW", "TDCR"]
    titles = [i18n.T("TPR (higher better)", "检出率 TPR（越高越好）"),
              i18n.T("FPR (lower better)", "误报率 FPR（越低越好）"),
              i18n.T("TTW / s (higher better)", "预警提前量 TTW / s（越大越好）"),
              i18n.T("TDCR (higher better)", "触发连续覆盖 TDCR（越高越好）")]
    fig, axes = plt.subplots(1, 4, figsize=(10.2, 2.8))
    for ax, k, t in zip(axes, keys, titles):
        v = [res["macro"][n][k] for n in names]
        e = [res["std"][n][k] for n in names]
        bars = ax.bar(range(len(names)), v, yerr=e, capsize=2.5,
                      color=[COLOR[n] for n in names], width=0.62,
                      edgecolor="white", linewidth=0.6,
                      error_kw=dict(lw=0.8, ecolor=S.INK))
        bars[0].set_edgecolor(S.INK)
        bars[0].set_linewidth(1.0)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([label(n) for n in names], rotation=30, ha="right")
        ax.set_title(t, fontsize=8.6)
        ax.tick_params(axis="x", length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=S.GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig("%s.%s" % (out, ext), dpi=300, facecolor="white")
    plt.close(fig)


def fig_ttw(res, names, out):
    """预警覆盖率 × 条件提前量：解释"为什么 RSS 的 TTW|命中 高却不算更好"。"""
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for n in names:
        x = res["macro"][n]["TTW_hit"]
        y = res["macro"][n]["TTW_cond"]
        ax.scatter([x], [y], s=74 if n == "Ours" else 44, color=COLOR[n],
                   edgecolor=S.INK if n == "Ours" else "white",
                   linewidth=1.0 if n == "Ours" else 0.6, zorder=3)
        ax.annotate(label(n), (x, y), textcoords="offset points",
                    xytext={"THW": (-34, -14), "NC Field": (9, 1)}.get(n, (7, 4)),
                    fontsize=7.6, color=S.INK)
    ax.set_xlabel(i18n.T("Warning coverage (fraction of intervals warned early)",
                         "预警覆盖率（提前报警的区间比例）"))
    ax.set_ylabel(i18n.T("TTW on warned intervals / s", "命中区间上的提前量 / s"))
    ax.grid(color=S.GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig("%s.%s" % (out, ext), dpi=300, facecolor="white")
    plt.close(fig)


def fig_timeline(cases, keys, budget, out, n_show=3):
    thrs = {}
    for m, _ in keys:
        for ds in DATASETS:
            sub = [c for c in cases if c["dataset"] == ds]
            if sub:
                thrs[(m, ds)] = pick_threshold(sub, m, budget)
    # 选例**只看真值**：恰好一个冲突区间、长度适中。用方法分数挑例是择优偏差。
    cand = [c for c in cases if 8 <= int(c["y_onset"].sum()) <= 60
            and len(intervals(c["y_onset"])) == 1]
    cand.sort(key=lambda c: (-int(c["y_onset"].sum()), c["dataset"],
                             c["recording"]))
    seen, pick = set(), []
    for c in cand:
        if c["dataset"] in seen:
            continue
        seen.add(c["dataset"])
        pick.append(c)
        if len(pick) >= n_show:
            break
    if not pick:
        print("  （没有合适的代表性案例，跳过时域图）")
        return
    fig, axes = plt.subplots(len(pick), 1,
                             figsize=(6.6, 2.0 * len(pick) + 0.6))
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, pick):
        dt = c["stride"] / c["fps"]
        t = np.arange(len(c["y_onset"])) * dt
        for s, e in intervals(c["y_onset"]):
            ax.axvspan(t[s], t[e], color="#f2d6d2", zorder=0,
                       label=i18n.T("GT conflict interval", "真值冲突区间"))
        for m, name in keys:
            v = c["scores"][m].astype(float)
            thr = thrs.get((m, c["dataset"]))
            if thr is None or not np.isfinite(thr):
                continue
            lo, hi = float(v.min()), float(v.max())
            # 映射到"相对判警阈值"的统一刻度：1.0 = 恰好达到阈值
            den = max(hi - thr, thr - lo, 1e-6)
            ax.plot(t, 1.0 + (v - thr) / den, ls=STYLE[name], color=COLOR[name],
                    lw=1.5 if name == "Ours" else 1.0, label=label(name))
        ax.axhline(1.0, color=S.MUTED, lw=0.8, ls="--")
        ax.set_ylabel(i18n.T("score / threshold", "分数 / 阈值"), fontsize=8)
        ax.set_title("%s  r%d  ego %d  —  %s"
                     % (c["dataset"], c["recording"], c["ego"],
                        tr_behavior(c.get("behavior") or "")),
                     fontsize=8.4, loc="left")
        ax.set_xlim(t[0], t[-1])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[-1].set_xlabel(i18n.T("time / s", "时间 / s"))
    h, l = axes[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=6,
               frameon=False, fontsize=7.4, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig("%s.%s" % (out, ext), dpi=300, facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="zh", choices=("zh", "en"))
    ap.add_argument("--frames", nargs="+", default=["runs/benchmark/hpool/*.json"])
    ap.add_argument("--labels-pred", nargs="+",
                    default=["runs/benchmark/labels_pred/*.json"])
    ap.add_argument("--labels-onset", nargs="+",
                    default=["runs/benchmark/labels_onset/*.json"])
    ap.add_argument("--results", default="runs/benchmark/results_holdout.json")
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--out-dir", default="runs/benchmark/figs_holdout")
    a = ap.parse_args()

    S.apply(a.lang)
    i18n.set_lang(a.lang)
    res = json.load(open(os.path.join(ROOT, a.results), encoding="utf-8"))
    cases = load(a.frames, a.labels_pred, a.labels_onset,
                 int(res["close"]), int(res["min_len"]))
    ncf = res["ncf_variant"]
    keys = [("ours", "Ours"), ("s_ttc", "TTC"), ("s_thw", "THW"),
            ("s_rss", "RSS"), (ncf, "NC Field")]
    names = [n for _, n in keys] + ["TTC+QTP"]

    od = os.path.join(ROOT, a.out_dir)
    os.makedirs(od, exist_ok=True)
    sfx = i18n.suffix()
    fig_roc(cases, keys, os.path.join(od, "holdout_roc" + sfx))
    fig_metrics(res, names, os.path.join(od, "holdout_metrics" + sfx))
    fig_ttw(res, names, os.path.join(od, "holdout_ttw" + sfx))
    fig_timeline(cases, keys, a.budget,
                 os.path.join(od, "holdout_timeline" + sfx))
    print("→", od, "(lang=%s)" % a.lang)
    return 0


if __name__ == "__main__":
    sys.exit(main())
