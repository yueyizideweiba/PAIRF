#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""LRP 边界门控的三图（中英双语），数据来自 `runs/kg_cases/gate_stats.json`。

回答三个问题：
  1. `fig_gate_arms`   四条判据规则的召回/精度/F1 差多少      → 报告用（两栏）
  2. `fig_gate_ds`     各数据集漏危率的降幅                    → 报告用（与左图并排）
  3. `fig_gate_slide`  PPT 用：指标柱 + 分数据集 + τ-k 前沿

用法：
    python tools/plot_lrp_gate.py --lang both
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

FSC = 1.0


def _fs(x):
    return x * FSC


def load():
    with open(os.path.join(ROOT, "runs", "kg_cases", "gate_stats.json"),
              encoding="utf-8") as fh:
        return json.load(fh)


def _clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(direction="out", length=2.6, width=0.7)


RULES = (("off", "移除知识图谱", "KG removed"),
         ("kg", "仅预算跟踪", "budget only"),
         ("kg_lrp", "完整框架", "full"))


def metrics_of(d, key):
    if key == "lrp_only":
        return d["gate_only"]
    return d["arms"][key]["metrics"]


def panel_bars(ax, d, tag="(a)"):
    names = [T(en, zh) for _, zh, en in RULES] + [T("LRP boundary only", "仅 LRP 边界")]
    keys = [k for k, _, _ in RULES] + ["lrp_only"]
    rec = [metrics_of(d, k)["recall"] for k in keys]
    pre = [metrics_of(d, k)["precision"] for k in keys]
    f1 = [metrics_of(d, k)["f1"] for k in keys]
    x = np.arange(len(keys))
    w = 0.26
    ax.bar(x - w, rec, w, color=S.ACCENT3, lw=0,
           label=T("recall / %", "召回率 / %"))
    ax.bar(x, pre, w, color=S.ACCENT2, lw=0,
           label=T("precision / %", "精度 / %"))
    ax.bar(x + w, f1, w, color=S.MUTED, lw=0, label=T("F1", "F1"))
    for xi, v in zip(x - w, rec):
        ax.text(xi, v + 1.2, "%.0f" % v, ha="center", fontsize=_fs(6.4), color=S.INK)
    for xi, v in zip(x, pre):
        ax.text(xi, v + 1.2, "%.0f" % v, ha="center", fontsize=_fs(6.4), color=S.INK)
    for xi, v in zip(x + w, f1):
        ax.text(xi, v + 1.2, "%.0f" % v, ha="center", fontsize=_fs(6.4), color=S.INK)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=_fs(7.0))
    ax.set_ylabel(T("metric / %", "指标 / %"))
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.02),
              ncol=3, handlelength=1.1, columnspacing=1.2, borderaxespad=0.0)
    ax.set_title(T("%s four decision rules on the same 1500 frames" % tag,
                   "%s 四条判据规则，同一 1500 帧" % tag), loc="left", pad=20)
    _clean(ax)


def panel_ds(ax, d, tag="(b)"):
    ds = ("highD", "exiD", "inD", "rounD")
    off = [d["by_dataset"]["off"][x]["miss"] for x in ds]
    kg = [d["by_dataset"]["kg"][x]["miss"] for x in ds]
    full = [d["by_dataset"]["kg_lrp"][x]["miss"] for x in ds]
    y = np.arange(len(ds))
    h = 0.26
    ax.barh(y - h, off, h, color=S.MUTED, lw=0,
            label=T("KG removed", "移除知识图谱"))
    ax.barh(y, kg, h, color=S.ACCENT2, lw=0,
            label=T("budget only", "仅预算跟踪"))
    ax.barh(y + h, full, h, color=S.ACCENT3, lw=0,
            label=T("full", "完整框架"))
    for yi, v in zip(y + h, full):
        ax.text(v + 1.0, yi, "%.1f" % v, va="center", fontsize=_fs(6.4), color=S.INK)
    ax.set_yticks(y)
    ax.set_yticklabels(ds, fontsize=_fs(7.4))
    ax.invert_yaxis()
    ax.set_xlim(0, max(off + full) * 1.22 + 2)
    ax.set_xlabel(T("missed hazards / %", "漏危率 / %"))
    ax.legend(frameon=False, loc="lower right", fontsize=_fs(6.4),
              handlelength=1.0, handletextpad=0.5, labelspacing=0.35)
    ax.set_title(T("%s missed hazards by dataset" % tag,
                   "%s 各数据集的漏危率" % tag), loc="left", pad=4)
    _clean(ax)


def panel_frontier(ax, d, tag="(c)"):
    """τ×k 的工作点前沿：漏危率对误报率，标出三个臂的位置。"""
    pts = [s for s in d["sweep"] if s["k"] == 2]
    pts.sort(key=lambda s: s["fa"])
    ax.plot([p["fa"] for p in pts], [p["miss"] for p in pts], "o-", ms=2.8,
            lw=1.0, color=S.ACCENT3)
    for p in pts:
        if abs(p["tau"] - d["tau"]) < 1e-9:
            ax.plot([p["fa"]], [p["miss"]], "o", ms=5.2, mfc="white",
                    mec=S.ACCENT3, mew=1.0)
            ax.annotate(T("$\\tau$=%.1f" % p["tau"], "$\\tau$=%.1f" % p["tau"]),
                        (p["fa"], p["miss"]), textcoords="offset points",
                        xytext=(4, 7), fontsize=_fs(6.4), color=S.INK)
    ax.annotate(T("$\\tau$ 0.2$\\rightarrow$0.8", "$\\tau$ 0.2$\\rightarrow$0.8"),
                (pts[len(pts) // 2]["fa"], pts[len(pts) // 2]["miss"]),
                textcoords="offset points", xytext=(-6, -13),
                fontsize=_fs(6.2), color=S.ACCENT3)
    for key, zh, en in (("off", "移除知识图谱", "KG removed"),
                        ("kg", "仅预算跟踪", "budget only")):
        m = d["arms"][key]["metrics"]
        ax.plot([m["fa"]], [m["miss"]], "s", ms=4.2,
                color=S.MUTED if key == "off" else S.ACCENT2)
        ax.annotate(T(en, zh), (m["fa"], m["miss"]), textcoords="offset points",
                    xytext=(6, 6) if key == "off" else (6, -11),
                    fontsize=_fs(6.4),
                    color=S.MUTED if key == "off" else S.ACCENT2)
    g = d["gate_only"]
    ax.plot([g["fa"]], [g["miss"]], "^", ms=4.6, color=S.ACCENT4)
    ax.annotate(T("LRP only", "仅 LRP"), (g["fa"], g["miss"]),
                textcoords="offset points", xytext=(4, -10),
                fontsize=_fs(6.4), color=S.ACCENT4)
    ax.set_xlabel(T("false alarms / %", "误报率 / %"))
    ax.set_ylabel(T("missed hazards / %", "漏危率 / %"))
    ax.set_xlim(22, 64)
    ax.set_ylim(-8, 62)
    ax.set_title(T("%s operating points" % tag, "%s 工作点" % tag), loc="left", pad=4)
    _clean(ax)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="both", choices=("en", "zh", "both"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "runs", "figs"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    global FSC
    for lang in (["en", "zh"] if a.lang == "both" else [a.lang]):
        S.apply(lang)
        i18n.set_lang(lang)
        d = load()

        FSC = 1.0
        fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75),
                                 gridspec_kw=dict(width_ratios=[1.5, 1.0], wspace=0.30))
        panel_bars(axes[0], d)
        panel_ds(axes[1], d)
        fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.175)
        p = os.path.join(a.outdir, "fig_gate_arms_%s" % lang)
        fig.savefig(p + ".png", dpi=400, facecolor="white")
        fig.savefig(p + ".pdf", facecolor="white")
        plt.close(fig)

        FSC = 1.45
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.05),
                                 gridspec_kw=dict(width_ratios=[1.45, 1.0, 1.15],
                                                  wspace=0.30))
        panel_bars(axes[0], d, tag="(a)")
        panel_ds(axes[1], d, tag="(b)")
        panel_frontier(axes[2], d, tag="(c)")
        fig.subplots_adjust(left=0.045, right=0.99, top=0.79, bottom=0.145)
        q = os.path.join(a.outdir, "fig_gate_slide_%s" % lang)
        fig.savefig(q + ".png", dpi=300, facecolor="white")
        fig.savefig(q + ".pdf", facecolor="white")
        plt.close(fig)
        FSC = 1.0
        print("→", p, q)
    return 0


if __name__ == "__main__":
    sys.exit(main())
