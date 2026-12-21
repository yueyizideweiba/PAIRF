#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Improved Figures 1 and 9 for the action-conditioned avoidability paper.

Figure 1 is redrawn as the three-layer structure used in the revision:
risk-estimation layer -> avoidability-decision layer -> online-update layer.
Figure 9 adds the same-QTP strong baselines (TTC+QTP, Ru-Prob, GLR-C) to the
classic ROC comparison.  It reads the already merged cpool_strong benchmark.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "docs", "paper", "figures")
os.makedirs(OUT, exist_ok=True)

# Chinese labels render with the Windows CJK fonts available to the paper build.
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, name + "." + ext), dpi=300,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(12.0, 6.4))
    ax.set_xlim(0, 106)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Layer bands
    def band(x, y, w, h, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.25,rounding_size=1.2",
                                    facecolor=fc, edgecolor=ec, linewidth=0.8,
                                    zorder=0))

    band(8, 70, 90, 26, "#EDF5FC", "#7EA6CA")
    band(8, 37, 90, 27, "#EEF8EF", "#8BB594")
    band(8, 6, 90, 24, "#FCF6E8", "#C2A56A")

    # Left layer labels
    for y, text, color in [(83, "风险估计层", "#1F4E79"),
                           (50.5, "可规避性决策层", "#2E6B3A"),
                           (18, "在线更新层", "#7A5A1E")]:
        ax.text(3.2, y, text, rotation=90, ha="center", va="center",
                fontsize=13, color=color, fontweight="bold")

    def box(x, y, w, h, text, fc, ec, fs=9.2, fw="normal", color="#172B3A"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.15,rounding_size=0.6",
                                    facecolor=fc, edgecolor=ec, linewidth=0.9,
                                    zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=color, zorder=3, linespacing=1.35,
                fontweight=fw)

    def arrow(p0, p1, style="-", color="#39536A", lw=1.05, rad=0.0,
              z=1, label=None, lx=None, ly=None, ls_label="-"):
        ar = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=10,
                             linewidth=lw, color=color, linestyle=style,
                             connectionstyle=f"arc3,rad={rad}", zorder=z,
                             shrinkA=2, shrinkB=2)
        ax.add_patch(ar)
        if label:
            ax.text(lx if lx is not None else (p0[0] + p1[0]) / 2,
                    ly if ly is not None else (p0[1] + p1[1]) / 2,
                    label, ha="center", va="center", fontsize=8.2,
                    color=color, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="white",
                              edgecolor="none", alpha=0.86))

    # ---- risk-estimation layer ----
    box(11, 80, 17, 10, "场景输入与接触几何\n轨迹 · 车道 · 车辆尺寸",
        "#DCEAF7", "#5C88B5")
    box(32, 80, 18, 10, "QTP 多模态预测\n6 模态 + 模态外质量",
        "#DCEAF7", "#5C88B5")
    box(54, 80, 15, 10, "分裂共形校准\n逐步残差 → 等效尺度",
        "#DCEAF7", "#5C88B5")
    box(75, 77, 20, 16,
        "动作条件接触概率\n$P_{\\rm hit}(u)$\n"
        "闭式积分 · 相关块\n可达集模态外风险",
        "#D2E5F5", "#4A79A8", fs=8.7, fw="normal")
    arrow((28, 85), (32, 85))
    arrow((50, 85), (54, 85))
    arrow((69, 85), (75, 85))
    # Candidate-action arrow from decision layer to the risk layer
    arrow((40, 58.2), (85, 77), style=(0, (3, 2)), color="#5C88B5",
          lw=1.0, rad=-0.08, label="候选动作 $u$", lx=64, ly=68.0)

    # ---- decision layer ----
    box(11, 47, 17, 11, "摩擦圆与车辆能力\n候选动作库",
        "#DDEEDF", "#5F916A")
    box(32, 47, 19, 11, "两层嵌套动作集\n$U_c \\subset U_e$",
        "#DDEEDF", "#5F916A")
    box(54, 44.5, 20, 16,
        "两级可规避水平\n$A_c=1-\\min_{u\\in U_c}P_{\\rm hit}(u)$\n"
        "$A_e=1-\\min_{u\\in U_e}P_{\\rm hit}(u)$",
        "#D2E8D6", "#4D855A", fs=8.6)
    box(77, 47, 18, 11, "四级相态\n安全 · 预警\n危险 · 不可规避",
        "#C9E2CD", "#4D855A", fs=8.9, fw="bold")
    arrow((28, 52.5), (32, 52.5))
    arrow((51, 52.5), (54, 52.5))
    arrow((74, 52.5), (77, 52.5))
    arrow((84, 77), (84, 58.2), style="-", color="#5C88B5", lw=1.0,
          label="$P_{\\rm hit}(u)$", lx=87.4, ly=67.5)
    ax.text(86, 42.8, "输出：动作集合 + $A_c,A_e$ + 相态",
            ha="center", va="center", fontsize=8.5, color="#2E6B3A")

    # ---- online-update layer ----
    box(11, 15, 18, 11, "时序知识图谱\n快照 · 事件 · 语义边",
        "#F3E7CA", "#A9894C")
    box(34, 17, 22, 9, "风险预算跟踪\n一阶滤波 + 回弹",
        "#F6ECDA", "#A9894C")
    box(63, 17, 22, 9, "车道语义制动边界\n越界否决",
        "#F6ECDA", "#A9894C")
    arrow((29, 20.5), (34, 20.5), color="#8B6B2E")
    arrow((56, 20.5), (63, 20.5), color="#8B6B2E")
    # Evidence into the solver, drawn dotted to keep them distinct from the main chain.
    arrow((45, 26), (64, 44.5), style=(0, (4, 2)), color="#8B6B2E",
          lw=1.0, label="预算 $\\varepsilon_{\\rm eff}$", lx=50.0, ly=35.0)
    arrow((74, 26), (86, 47), style=(0, (4, 2)), color="#8B6B2E",
          lw=1.0, label="边界否决", lx=82.0, ly=35.0)
    ax.text(53, 9.0,
            "只提供预算与边界两类证据；不产生相态，不替代风险估计",
            ha="center", va="center", fontsize=8.6, color="#7A5A1E")

    # Closed-loop state write-back, routed outside the right edge.
    ax.add_patch(FancyArrowPatch((95, 52.5), (101, 52.5),
                                 arrowstyle="-", linewidth=0.8,
                                 color="#8A9AA6", linestyle=(0, (1, 2)),
                                 zorder=1, shrinkA=0, shrinkB=0))
    ax.add_patch(FancyArrowPatch((101, 52.5), (101, 98.0),
                                 arrowstyle="-", linewidth=0.8,
                                 color="#8A9AA6", linestyle=(0, (1, 2)),
                                 zorder=1, shrinkA=0, shrinkB=0))
    ax.add_patch(FancyArrowPatch((101, 98.0), (19.5, 98.0),
                                 arrowstyle="-", linewidth=0.8,
                                 color="#8A9AA6",
                                 linestyle=(0, (1, 2)), zorder=1,
                                 shrinkA=0, shrinkB=0))
    ax.add_patch(FancyArrowPatch((19.5, 98.0), (19.5, 90.2),
                                 arrowstyle="-|>", mutation_scale=10,
                                 linewidth=0.9, color="#8A9AA6",
                                 linestyle=(0, (1, 2)), zorder=1,
                                 shrinkA=0, shrinkB=2))
    ax.text(104.5, 71, "执行后状态回写", rotation=90, ha="center",
            va="center", fontsize=8.0, color="#6F808C")

    # Compact legend
    handles = [Line2D([0], [0], color="#39536A", lw=1.2),
               Line2D([0], [0], color="#8B6B2E", lw=1.2, ls=(0, (4, 2))),
               Line2D([0], [0], color="#8A9AA6", lw=1.0, ls=(0, (1, 2)))]
    ax.legend(handles, ["主计算链", "在线证据", "状态回写"],
              loc="lower left", bbox_to_anchor=(0.10, 0.008),
              ncol=3, frameon=False, fontsize=8.3,
              handlelength=2.2, columnspacing=1.8, borderaxespad=0.0)

    save(fig, "fig1_framework")


# ---------------------------------------------------------------------
# Figure 9
# ---------------------------------------------------------------------

def _roc(y, s):
    order = np.argsort(-s, kind="mergesort")
    yy = y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(~yy)
    tpr = np.concatenate([[0.0], tp / max(1, tp[-1])])
    fpr = np.concatenate([[0.0], fp / max(1, fp[-1])])
    return fpr, tpr


def fig9():
    import tools.score_holdout as SH

    methods = [
        ("ours", "本方法", "#1F5F99", "-", 2.4),
        ("s_ttc", "TTC", "#C0392B", (0, (4, 2)), 1.05),
        ("s_thw", "THW", "#E67E22", (0, (1, 1.5)), 1.0),
        ("s_rss", "RSS", "#2E8B57", (0, (5, 2, 1, 2)), 1.0),
        ("s_ncf_decay", "NC Field", "#8E5AA8", (0, (2, 2)), 1.0),
        ("s_ttc_qtp", "TTC+QTP", "#7F5539", (0, (4, 2)), 1.05),
        ("s_ru", "Ru-Prob", "#D45D9A", (0, (5, 2, 1, 2)), 1.0),
        ("s_glrc", "GLR-C", "#148F77", "-", 1.35),
        ("s_gssm", "GSSM", "#7F8C8D", (0, (1, 1.5)), 1.0),
        ("s_peak", "逐时峰值", "#B8860B", (0, (3, 1, 1, 1)), 1.05),
    ]
    # load() uses SH.ALL to pick score keys from cpool_strong rows.
    SH.ALL = [(m, m) for m, *_ in methods]
    cases = SH.load(
        [os.path.join(ROOT, "runs", "benchmark", "cpool_strong_full", "*.json")],
        [os.path.join(ROOT, "runs", "benchmark", "labels_pred", "*.json")],
        [os.path.join(ROOT, "runs", "benchmark", "labels_onset", "*.json")],
        3, 3,
    )
    datasets = ["highD", "exiD", "inD", "rounD"]
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.9), sharex=True, sharey=True)
    for ax, ds in zip(axes.ravel(), datasets):
        sub = [c for c in cases if c["dataset"] == ds]
        for key, name, color, ls, lw in methods:
            s = np.concatenate([c["scores"][key] for c in sub])
            y = np.concatenate([c["y"] for c in sub]).astype(bool)
            fpr, tpr = _roc(y, s)
            ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw,
                    label=name, solid_capstyle="round", alpha=0.95)
        ax.plot([0, 1], [0, 1], color="#B0B8C0", lw=0.75, zorder=0)
        ax.axvline(0.10, color="#7D8A95", lw=0.75, ls=":", zorder=0)
        ax.set_title(ds, fontsize=10.5, pad=4, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("误报率 FPR", fontsize=8.8, labelpad=2)
        ax.set_ylabel("检出率 TPR", fontsize=8.8, labelpad=2)
    # One shared legend below the panels.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Reorder legend to keep the proposed method first and the strong
    # baselines together at the end.
    fig.legend(handles, labels, loc="lower center",
               bbox_to_anchor=(0.5, 0.012), ncol=5, frameon=False,
               fontsize=7.6, handlelength=2.4, columnspacing=1.15,
               labelspacing=0.5)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.95, bottom=0.20,
                        wspace=0.12, hspace=0.25)
    save(fig, "fig9_strong_roc")
    print("figure 9 cases", len(cases))


if __name__ == "__main__":
    fig1()
    fig9()
    print("wrote", OUT)
