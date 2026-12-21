#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""知识图谱作为判据第二条通道的配对实验图（复合冲突标签）。

数据来自 `runs/kg_v3/kg_v3_stats.json`（`tools/analyze_kg_v3.py` 产出）：
12 个风险富集案例、1500 帧逐帧配对，真值标签为"未来 3 s 内车道感知面间距
< 1 m 或所需减速度 > 3 m/s^2"。

两栏：
  (a) 判决曲线。门控是一条"永不判安全"的否决通道，因此把它并入报警分数
      （越界即分数取 1）后可以直接比较不同误报预算下的召回。曲线在整段
      误报区间内都在无图谱之上，说明增益不是工作点移动的结果。
  (b) 2×2 因子分解：预算通道（事件族）与边界通道各自单独开启、同时开启，
      回答"两条通道各做了什么"。

产物：runs/figs/fig_gate_arms_{zh,en}.{png,pdf}，以及幻灯片版 fig_gate_slide_*。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.viz import style as S, i18n  # noqa: E402
from experiments.viz.i18n import T  # noqa: E402

FACTORS = (("off", "无知识图谱", "KG off"),
           ("gate_only", "仅边界通道", "boundary only"),
           ("kg_sem", "仅预算通道", "budget only"),
           ("kg_lrp2", "两条通道", "both channels"))


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(direction="out", length=2.6, width=0.7)


def _curve(points):
    """[(fa, recall)] → 单调包络。"""
    pts = sorted(points)
    env, best = [], 0.0
    for fa, rc in pts:
        best = max(best, rc)
        env.append((fa, best))
    return np.array(env)


def panel_roc(ax, points, tag="(a)"):
    """points: {arm: [(fa, recall)]}，由 stats['roc_curve'] 提供。"""
    off = _curve(points["off"])
    full = _curve(points["kg_lrp2"])
    ax.plot(off[:, 0], off[:, 1], color=S.MUTED, lw=1.3, ls="--",
            label=T("KG off (AUC %.3f)", "无知识图谱（AUC %.3f）") % points["auc"]["off"])
    ax.plot(full[:, 0], full[:, 1], color=S.ACCENT3, lw=1.6,
            label=T("full framework (AUC %.3f)", "完整框架（AUC %.3f）") % points["auc"]["kg_lrp2"])
    # 在无图谱的工作误报率处标出两条曲线的召回差
    fa0 = points["op_fa"]["off"]
    r0 = float(np.interp(fa0, off[:, 0], off[:, 1]))
    r1 = float(np.interp(fa0, full[:, 0], full[:, 1]))
    ax.vlines(fa0, r0, r1, color=S.ACCENT2, lw=1.1, ls=":")
    ax.plot([fa0, fa0], [r0, r1], "o", ms=3.2, color=S.ACCENT2, mfc="white", mew=1.0)
    ax.annotate(T("recall %.1f → %.1f", "召回 %.1f → %.1f") % (r0, r1),
                xy=(fa0, (r0 + r1) / 2), xytext=(-5, 0), textcoords="offset points",
                fontsize=6.4, color=S.ACCENT2, va="center", ha="right",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.1, alpha=0.92))
    ax.set_xlabel(T("false-alarm rate / %", "误报率 / %"))
    ax.set_ylabel(T("recall / %", "召回率 / %"))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.grid(alpha=0.22, lw=0.55)
    ax.legend(frameon=False, loc="lower right", fontsize=6.4, handlelength=1.6,
              borderpad=0.2, labelspacing=0.35)
    ax.set_title(T("%s decision curves, 1500 frames", "%s 判决曲线（1500 帧）") % tag,
                 loc="left", pad=4, fontsize=8.2)
    _clean(ax)


def panel_factors(ax, d, tag="(b)"):
    names = [T(en, zh) for _, zh, en in FACTORS]
    rec = [d["arms"][k]["metrics"]["recall"] for k, _, _ in FACTORS]
    fa = [d["arms"][k]["metrics"]["fa"] for k, _, _ in FACTORS]
    x = np.arange(len(FACTORS))
    w = 0.34
    b1 = ax.bar(x - w / 2, rec, w, color=S.ACCENT3, lw=0, label=T("recall / %", "召回 / %"))
    b2 = ax.bar(x + w / 2, fa, w, color=S.MUTED, lw=0, label=T("false alarm / %", "误报 / %"))
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.6,
                    "%.1f" % r.get_height(), ha="center", fontsize=6.1, color=S.INK)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.8)
    ax.set_ylim(0, 105)
    ax.set_ylabel(T("rate / %", "比率 / %"))
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2,
              fontsize=6.4, handlelength=1.1, columnspacing=1.2, borderaxespad=0.0)
    ax.set_title(T("%s two channels, 2×2 factorial", "%s 两条通道的 2×2 因子分解") % tag,
                 loc="left", pad=16, fontsize=8.2)
    _clean(ax)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default=os.path.join(ROOT, "runs", "kg_v3", "kg_v3_stats.json"))
    ap.add_argument("--lang", default="both", choices=("en", "zh", "both"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "runs", "figs"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for lang in (["en", "zh"] if a.lang == "both" else [a.lang]):
        S.apply(lang)
        i18n.set_lang(lang)
        d = load(a.stats)

        fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.95),
                                 gridspec_kw=dict(width_ratios=[1.12, 1.0], wspace=0.30))
        panel_roc(axes[0], d["roc_curve"])
        panel_factors(axes[1], d)
        fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.165)
        p = os.path.join(a.outdir, "fig_gate_arms_%s" % lang)
        fig.savefig(p + ".png", dpi=400, facecolor="white")
        fig.savefig(p + ".pdf", facecolor="white")
        plt.close(fig)
        print("→", p)

        old_sizes = {k: plt.rcParams[k] for k in
                     ("font.size", "axes.titlesize", "axes.labelsize",
                      "xtick.labelsize", "ytick.labelsize", "legend.fontsize")
                     if k in plt.rcParams}
        for k in old_sizes:
            try:
                plt.rcParams[k] = float(plt.rcParams[k]) * 1.35
            except (TypeError, ValueError):
                pass
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.1),
                                 gridspec_kw=dict(width_ratios=[1.10, 1.0], wspace=0.26))
        panel_roc(axes[0], d["roc_curve"], tag="(a)")
        panel_factors(axes[1], d, tag="(b)")
        fig.subplots_adjust(left=0.065, right=0.99, top=0.78, bottom=0.145)
        q = os.path.join(a.outdir, "fig_gate_slide_%s" % lang)
        fig.savefig(q + ".png", dpi=300, facecolor="white")
        fig.savefig(q + ".pdf", facecolor="white")
        plt.close(fig)
        for k, v in old_sizes.items():
            plt.rcParams[k] = v
        print("→", q)
    return 0


if __name__ == "__main__":
    sys.exit(main())
