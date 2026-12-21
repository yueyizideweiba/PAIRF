#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比实验配图：ROC、四指标对比、代表性案例时域曲线。中英双版。

用法：
    python3 tools/plot_benchmark_figs.py --lang zh
    python3 tools/plot_benchmark_figs.py --lang en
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
from tools.score_risk_methods import (load, roc, intervals, pick_threshold,  # noqa: E402
                                      alerts_of, METHODS)

COLOR = {"Ours": S.ACCENT, "TTC": S.ACCENT2, "THW": S.ACCENT3,
         "RSS": S.ACCENT4, "NC Field": "#6a4c93"}
STYLE = {"Ours": "-", "TTC": "--", "THW": "-.", "RSS": ":", "NC Field": (0, (3, 1, 1, 1))}


def label(name):
    return i18n.T(name, {"Ours": "本方法"}.get(name, name))


def fig_roc(cases, out):
    fig, ax = plt.subplots(figsize=(4.0, 3.5))
    for m, name in METHODS:
        x, y, auc = roc(cases, m)
        ax.plot(x, y, ls=STYLE[name], color=COLOR[name],
                lw=1.6 if name == "Ours" else 1.1,
                label="%s (AUC %.3f)" % (label(name), auc))
    ax.plot([0, 1], [0, 1], color=S.GRID, lw=0.8, zorder=0)
    ax.axvline(0.10, color=S.MUTED, lw=0.7, ls=":", zorder=0)
    ax.text(0.105, 0.03, i18n.T("FPR budget 10%", "误报预算 10%"),
            fontsize=7, color=S.MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(i18n.T("False positive rate", "误报率 FPR"))
    ax.set_ylabel(i18n.T("True positive rate", "检出率 TPR"))
    ax.legend(loc="lower right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=300, facecolor="white")
    fig.savefig(out + ".svg", facecolor="white")
    plt.close(fig)


def fig_metrics(res, out):
    keys = ["TPR", "FPR", "TTW", "TDCR"]
    titles = [i18n.T("TPR (higher better)", "检出率 TPR（越高越好）"),
              i18n.T("FPR (lower better)", "误报率 FPR（越低越好）"),
              i18n.T("TTW / s (higher better)", "预警提前量 TTW / s（越大越好）"),
              i18n.T("TDCR (higher better)", "触发连续覆盖 TDCR（越高越好）")]
    names = [n for _, n in METHODS]
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7))
    for ax, k, t in zip(axes, keys, titles):
        v = [res["methods"][n][k] for n in names]
        e = [res["methods"][n][k + "_std"] for n in names]
        bars = ax.bar(range(len(names)), v, yerr=e, capsize=2.5,
                      color=[COLOR[n] for n in names], width=0.62,
                      edgecolor="white", linewidth=0.6,
                      error_kw=dict(lw=0.8, ecolor=S.INK))
        bars[0].set_edgecolor(S.INK)
        bars[0].set_linewidth(1.0)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([label(n) for n in names], rotation=28, ha="right")
        ax.set_title(t, fontsize=8.6)
        ax.tick_params(axis="x", length=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=S.GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=300, facecolor="white")
    fig.savefig(out + ".svg", facecolor="white")
    plt.close(fig)


def fig_timeline(cases, budget, out, n_show=3):
    """代表性案例的时域对比：各方法的归一化报警分数 + 真值区间阴影。"""
    thrs = {m: pick_threshold(cases, m, budget) for m, _ in METHODS}
    # 案例的挑选标准**只看真值**，不看任何方法的输出：恰好一个风险区间、区间长度
    # 适中（10–70 帧）、区间两侧都有足够的正常帧可看。再按区间长度排序，每个数据集
    # 取一例。用"本方法分数最高"来挑案例是明显的择优偏差，审稿人一眼就能看出来。
    cand = [c for c in cases if 10 <= int(c["y"].sum()) <= 70
            and len(intervals(c["y"])) == 1]
    cand.sort(key=lambda c: (-int(c["y"].sum()), c["dataset"], c["recording"]))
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
    fig, axes = plt.subplots(len(pick), 1, figsize=(6.6, 2.0 * len(pick) + 0.5),
                             sharex=False)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, pick):
        dt = c["stride"] / c["fps"]
        t = np.arange(len(c["y"])) * dt
        for s, e in intervals(c["y"]):
            ax.axvspan(t[s], t[e], color="#f2d6d2", zorder=0,
                       label=i18n.T("GT risk interval", "真值风险区间"))
        for m, name in METHODS:
            v = c["scores"][m].astype(float)
            thr = thrs[m]
            lo, hi = float(v.min()), float(v.max())
            # 把各方法的分数线性映射到"相对判警阈值"的统一刻度：
            # 1.0 = 恰好达到阈值，便于在同一张图上比较触发时刻。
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
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel(i18n.T("time / s", "时间 / s"))
    h, l = axes[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=6,
               frameon=False, fontsize=7.4, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig(out + ".png", dpi=300, facecolor="white")
    fig.savefig(out + ".svg", facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="zh", choices=("zh", "en"))
    ap.add_argument("--frames", nargs="+", default=["runs/benchmark/pool/*.json"])
    ap.add_argument("--labels", nargs="+",
                    default=["runs/benchmark/labels_parts/*.json"])
    ap.add_argument("--results", default="runs/benchmark/results.json")
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--out-dir", default="runs/benchmark/figs")
    a = ap.parse_args()

    S.apply(a.lang)
    i18n.set_lang(a.lang)
    cases = load(a.frames, a.labels, 3, 3)
    res = json.load(open(os.path.join(ROOT, a.results), encoding="utf-8"))
    od = os.path.join(ROOT, a.out_dir)
    os.makedirs(od, exist_ok=True)
    sfx = i18n.suffix()
    fig_roc(cases, os.path.join(od, "bench_roc" + sfx))
    fig_metrics(res, os.path.join(od, "bench_metrics" + sfx))
    fig_timeline(cases, a.budget, os.path.join(od, "bench_timeline" + sfx))
    print("→", od, "(lang=%s)" % a.lang)
    return 0


if __name__ == "__main__":
    sys.exit(main())
