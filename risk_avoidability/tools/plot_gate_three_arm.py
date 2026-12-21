#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""知识图谱三臂配对实验图（表 4-5 口径，1500 帧、车道感知标签）。

与 `plot_lrp_gate.py` 的区别：后者画的是早期四臂/AUC 那一版（同标签下
1500 帧只有 95 个正例），本文 4.7 节改用车道感知标签后正例为 188，
四臂实验被三臂取代，原图与图注、表 4-5 已对不上。此脚本按表 4-5
的数值重画，供论文与汇报共用同一张图：

    (a) 三条判据规则的召回率、精度与 F1
    (b) 三种判据下的相态构成（1500 帧）

用法：
    python tools/plot_gate_three_arm.py --lang both
"""
from __future__ import annotations

import argparse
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

# 表 4-5：同一 1500 帧，188 帧真实近碰
ARMS = (
    # 名称(zh, en), 召回, 精度, F1, 相态计数 安全/预警/危险/不可规避
    (("移除知识图谱", "KG removed"), 84.6, 21.9, 34.8, (775, 166, 69, 490)),
    (("仅事件族与预算", "events + budget"), 87.8, 21.4, 34.4, (729, 160, 89, 522)),
    (("完整框架", "full framework"), 91.0, 16.9, 28.5, (487, 401, 90, 522)),
)
PHASE_KEYS = ("safe", "warning", "danger", "occurrence")


def _clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(direction="out", length=2.6, width=0.7)


def panel_bars(ax):
    names = [T(en, zh) for (zh, en), *_ in ARMS]
    rec = [a[1] for a in ARMS]
    pre = [a[2] for a in ARMS]
    f1 = [a[3] for a in ARMS]
    x = np.arange(len(ARMS))
    w = 0.26
    ax.bar(x - w, rec, w, color=S.ACCENT3, lw=0, label=T("recall / %", "召回率 / %"))
    ax.bar(x, pre, w, color=S.ACCENT2, lw=0, label=T("precision / %", "精度 / %"))
    ax.bar(x + w, f1, w, color=S.MUTED, lw=0, label=T("F1", "F1"))
    for xi, v in list(zip(x - w, rec)) + list(zip(x, pre)) + list(zip(x + w, f1)):
        ax.text(xi, v + 1.4, "%.1f" % v, ha="center", fontsize=6.3, color=S.INK)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.2)
    ax.set_ylabel(T("metric / %", "指标 / %"))
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01),
              ncol=3, handlelength=1.0, columnspacing=1.1, borderaxespad=0.0,
              fontsize=7.0)
    ax.set_title(T("(a) three rules on the same 1500 frames",
                   "(a) 三条判据规则，同一 1500 帧"), loc="left", pad=19, fontsize=9.0)
    _clean(ax)


def panel_phases(ax):
    names = [T(en, zh) for (zh, en), *_ in ARMS]
    counts = np.array([a[4] for a in ARMS], dtype=float)
    frac = counts / counts.sum(axis=1, keepdims=True) * 100.0
    y = np.arange(len(ARMS))
    left = np.zeros(len(ARMS))
    for j, k in enumerate(PHASE_KEYS):
        ax.barh(y, frac[:, j], left=left, height=0.55,
                color=S.PHASE_COLORS[k], lw=0,
                label=T(S.PHASE_LABEL[k], {"safe": "安全", "warning": "预警",
                                           "danger": "危险",
                                           "occurrence": "不可规避"}[k]))
        for yi, (l, f) in enumerate(zip(left, frac[:, j])):
            if f >= 6.0:
                ax.text(l + f / 2, yi, "%.0f" % f, ha="center", va="center",
                        fontsize=6.2, color="white")
        left += frac[:, j]
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(T("share of frames / %", "帧数占比 / %"))
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01),
              ncol=4, handlelength=0.9, columnspacing=0.9, borderaxespad=0.0,
              fontsize=6.6)
    ax.set_title(T("(b) phase composition", "(b) 相态构成"), loc="left", pad=19,
                 fontsize=9.0)
    _clean(ax)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="both", choices=("en", "zh", "both"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "runs", "figs"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for lang in (["en", "zh"] if a.lang == "both" else [a.lang]):
        S.apply(lang)
        i18n.set_lang(lang)
        fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75),
                                 gridspec_kw=dict(width_ratios=[1.35, 1.0],
                                                  wspace=0.34))
        panel_bars(axes[0])
        panel_phases(axes[1])
        fig.subplots_adjust(left=0.08, right=0.985, top=0.79, bottom=0.175)
        p = os.path.join(a.outdir, "fig_gate_arms_%s" % lang)
        fig.savefig(p + ".png", dpi=400, facecolor="white")
        fig.savefig(p + ".pdf", facecolor="white")
        plt.close(fig)
        print("→", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
