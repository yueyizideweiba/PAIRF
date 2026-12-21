#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""时序知识图谱实验的三张图（中英双语）。

数据来自 `tools/analyze_kg.py` 拉平的长表 `runs/kg_cases/series.csv`：
同一 12 个案例、同一 1500 帧，只切换 ε 策略（固定 0.05 ↔ 知识图谱跟踪）。

三张图各回答一个问题：
  1. `fig_kg_epsilon`  ε 到底动了多少、按场景差多少      → 12 条轨迹 + 分数据集 ECDF
  2. `fig_kg_flips`    相态为什么变                       → 迁移矩阵 + (ε, p_hit0) 散点
  3. `fig_kg_slide`    给 PPT 用的三联版                  → 上面三块并排，高度压缩

产物：runs/figs/fig_kg_{epsilon,flips,slide}_{zh,en}.{png,pdf}

用法：
    python tools/plot_kg_figs.py --lang both
"""
from __future__ import annotations

import argparse
import collections
import csv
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

# 字号统一乘以 _FSC：报告图按 6.9 in 排版取 1.0；给 PPT 的 2x2 版画布更宽，
# 元素相对更小，取 1.5 左右才不会在投影上糊成一团。
FSC = 1.0


def _fs(x):
    return x * FSC


BASE_EPS = 0.05
FLOOR_EPS = 0.01
DATASETS = ("highD", "exiD", "inD", "rounD")
DS_COLOR = {"highD": S.ACCENT, "exiD": S.ACCENT2,
            "inD": S.ACCENT3, "rounD": S.ACCENT4}


def load_rows():
    p = os.path.join(ROOT, "runs", "kg_cases", "series.csv")
    with open(p, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("frame", "events", "n_T1", "n_T2", "n_T3", "n_T4"):
            r[k] = int(r[k])
        for k in ("eps_off", "eps_kg", "eps_kg_after", "p_hit0_off",
                  "p_hit0_kg", "a_c_kg", "a_e_kg"):
            v = r.get(k)
            r[k] = float(v) if v not in (None, "") else None
    return rows


def by_case(rows):
    out = collections.OrderedDict()
    for r in rows:
        out.setdefault((r["dataset"], r["case"]), []).append(r)
    for v in out.values():
        v.sort(key=lambda r: r["frame"])
    return out


def _clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(direction="out", length=2.6, width=0.7)


# ----------------------------------------------------------------- 面板
def panel_traj(ax, cases, legend=True, tag="(a)"):
    """12 条 ε 轨迹 + 跨案例中位数；基线、下界各一条参考线。"""
    xs = np.arange(125)
    stack = []
    for (ds, case), rec in cases.items():
        e = np.array([r["eps_kg"] for r in rec])
        ax.plot(np.arange(len(e)), e, color=DS_COLOR[ds], lw=0.55, alpha=0.45,
                zorder=2)
        if len(e) == 125:
            stack.append(e)
    if stack:
        med = np.median(np.array(stack), axis=0)
        ax.plot(xs, med, color=S.INK, lw=1.5, zorder=4,
                label=T("median over 12 cases", "12 案例中位数"))
    ax.axhline(BASE_EPS, color=S.MUTED, lw=0.9, ls=(0, (5, 3)), zorder=1)
    ax.axhline(FLOOR_EPS, color=S.ACCENT2, lw=0.9, ls=(0, (1.5, 2)), zorder=1)
    ax.text(124, BASE_EPS + 0.0018, T("base $\\varepsilon_0=0.05$",
                                      "基线 $\\varepsilon_0=0.05$"),
            ha="right", va="bottom", fontsize=_fs(7.2), color=S.MUTED)
    ax.text(124, FLOOR_EPS + 0.0018, T("floor 0.01 (never reached)",
                                       "下界 0.01（从未触及）"),
            ha="right", va="bottom", fontsize=_fs(7.2), color=S.ACCENT2)
    ax.set_xlim(0, 124)
    ax.set_ylim(0.0, 0.058)
    ax.set_xlabel(T("frame index within case", "案例内帧序"))
    ax.set_ylabel(T("risk budget $\\varepsilon_{\\rm kg}(t)$",
                    "风险预算 $\\varepsilon_{\\rm kg}(t)$"))
    ax.set_title(T("%s tracked budget, 12 cases ($n=1500$)" % tag,
                   "%s 跟踪得到预算，12 个案例（$n=1500$）" % tag),
                 loc="left", pad=4)
    # 回升步进占比：单向棘轮应为 0，实测一半以上的步进是回升
    up = tot = 0
    for rec in cases.values():
        e = [r["eps_kg"] for r in rec]
        up += sum(1 for a, b in zip(e, e[1:]) if b > a + 1e-6)
        tot += max(0, len(e) - 1)
    ax.text(0.5, 0.0015,
            T("upward steps %d/%d (%.0f%%): not a ratchet"
              % (up, tot, 100.0 * up / max(1, tot)),
              "回升步进 %d/%d（%.0f%%），不是单向棘轮"
              % (up, tot, 100.0 * up / max(1, tot))),
            fontsize=_fs(6.9), color=S.MUTED, va="bottom")
    if legend:
        h, l = ax.get_legend_handles_labels()
        ax.legend(h, l, loc="upper left", frameon=False)
    _clean(ax)


def panel_ecdf(ax, rows, tag="(b)"):
    for ds in DATASETS:
        v = np.sort([r["eps_kg"] for r in rows if r["dataset"] == ds])
        y = np.arange(1, len(v) + 1) / len(v)
        ax.step(v, y, where="post", color=DS_COLOR[ds], lw=1.1, label=ds)
    ax.axvline(BASE_EPS, color=S.MUTED, lw=0.9, ls=(0, (5, 3)))
    ax.set_xlim(0.017, 0.056)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(T("tracked budget $\\varepsilon_{\\rm kg}$",
                    "跟踪预算 $\\varepsilon_{\\rm kg}$"))
    ax.set_ylabel(T("cumulative fraction of frames", "帧累计占比"))
    ax.set_title(T("%s distribution by dataset" % tag,
                   "%s 分数据集的分布" % tag),
                 loc="left", pad=4)
    ax.legend(loc="lower right", frameon=False)
    _clean(ax)


def panel_matrix(ax, rows, tag="(a)"):
    P = ("safe", "warning", "danger", "occurrence")
    idx = {p: i for i, p in enumerate(P)}
    M = np.zeros((4, 4))
    for r in rows:
        M[idx[r["phase_off"]], idx[r["phase_kg"]]] += 1
    show = np.log10(M + 1)
    im = ax.imshow(show, cmap="Blues", vmin=0, vmax=np.log10(M.max() + 1))
    for i in range(4):
        for j in range(4):
            v = int(M[i, j])
            if v == 0:
                continue
            ax.text(j, i, "%d" % v, ha="center", va="center", fontsize=_fs(7.4),
                    color="white" if show[i, j] > 0.62 * show.max() else S.INK)
    short = {"safe": T("safe", "安全"), "warning": T("warn", "预警"),
             "danger": T("danger", "危险"), "occurrence": T("Unav.", "不可规避")}
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels([short[p] for p in P], fontsize=_fs(7.4))
    ax.set_yticklabels([short[p] for p in P], fontsize=_fs(7.4))
    ax.set_xlabel(T("with knowledge graph (off $\\rightarrow$ on)",
                    "接入知识图谱后（关 $\\rightarrow$ 开）"))
    ax.set_ylabel(T("budget fixed at 0.05", "预算固定 0.05"))
    ax.set_title(T("%s phase migration, paired frames" % tag,
                   "%s 相态迁移，逐帧配对" % tag),
                 loc="left", pad=4)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)


def panel_band(ax, rows, tag="(b)"):
    """59 个翻转帧：预算 ε 落到接触概率 p 之下，段长即"跨过去的距离"。

    52 帧的 p 本来就在基线 0.05 以内，翻转完全由 ε 下探造成；另有 7 帧 p 已超基线，
    翻转来自可保证水平跨越 1−ε，单独用空心点标出，不与前 52 帧混为一谈。
    """
    fl = [r for r in rows if r["phase_off"] != r["phase_kg"]]
    fl.sort(key=lambda r: r["eps_kg"])
    n52 = sum(1 for r in fl if r["p_hit0_kg"] <= BASE_EPS + 1e-9)
    for i, r in enumerate(fl):
        e, p = r["eps_kg"], r["p_hit0_kg"]
        inside = p <= BASE_EPS + 1e-9
        ax.plot([e, p], [i, i], color=S.INK if inside else S.MUTED,
                lw=1.1 if inside else 0.9, ls="-" if inside else (0, (2, 1.4)),
                zorder=3, alpha=0.85)
        ax.plot([e], [i], marker="o", ms=2.6, color=S.ACCENT2, zorder=4,
                fillstyle="full" if inside else "none",
                markeredgecolor=S.ACCENT2, markeredgewidth=0.7)
    ax.axvline(BASE_EPS, color=S.MUTED, lw=0.9, ls=(0, (5, 3)), zorder=1)
    ax.text(BASE_EPS + 0.0012, -1.1, T("base 0.05", "基线 0.05"),
            fontsize=_fs(6.6), color=S.MUTED, va="bottom")
    ax.set_xlim(0.018, 0.088)
    ax.set_ylim(-1.5, len(fl) + 9)
    ax.set_yticks([])
    ax.set_xlabel(T("$\\varepsilon_{\\rm kg}$ (dot) $\\rightarrow$ $p_{\\rm hit0}$ (end of segment)",
                    "$\\varepsilon_{\\rm kg}$（圆点）$\\rightarrow$ $p_{\\rm hit0}$（段端点）"))
    ax.set_title(T("%s each escalation: the budget crossed the risk" % tag,
                   "%s 每次升级都是预算跨过了风险" % tag),
                 loc="left", pad=4)
    ax.text(0.0195, len(fl) + 8.4,
            T("%d/59: $\\varepsilon < p_{\\rm hit0} \\leq 0.05$\n"
              "hollow dot: $p_{\\rm hit0}>0.05$, flip via $1-\\varepsilon$"
              % n52,
              "%d/59：$\\varepsilon < p_{\\rm hit0} \\leq 0.05$\n"
              "空心点：$p_{\\rm hit0}>0.05$，由 $1-\\varepsilon$ 触发" % n52),
            fontsize=_fs(6.3), color=S.MUTED, va="top")
    _clean(ax)


def panel_cases(ax, cases, tag="(d)"):
    """每案例的翻转帧数：效果落在哪些案例上，一眼可见。"""
    names, vals, cols = [], [], []
    for (ds, case), rec in cases.items():
        names.append("%s %s" % (ds, case.replace("_", ":")))
        vals.append(sum(1 for r in rec if r["phase_off"] != r["phase_kg"]))
        cols.append(DS_COLOR[ds])
    ys = np.arange(len(names))
    ax.barh(ys, vals, color=cols, height=0.62, lw=0)
    for y, v in zip(ys, vals):
        ax.text(v + 0.25, y, str(v), va="center", fontsize=_fs(6.6), color=S.INK)
    ax.set_yticks(ys)
    ax.set_yticklabels(names, fontsize=_fs(6.6))
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.18 + 1)
    ax.set_xlabel(T("frames whose phase changed (of 125)",
                    "相态改变的帧数（每案例 125 帧）"))
    ax.set_title(T("%s where the change lands" % tag,
                   "%s 改变落在哪些案例上" % tag),
                 loc="left", pad=4)
    _clean(ax)


# ----------------------------------------------------------------- 组装
def build_report(lang, outdir):
    S.apply(lang)
    i18n.set_lang(lang)
    rows = load_rows()
    cases = by_case(rows)

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75),
                             gridspec_kw=dict(width_ratios=[1.35, 1.0],
                                              wspace=0.28))
    panel_traj(axes[0], cases)
    panel_ecdf(axes[1], rows)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.155)
    p1 = os.path.join(outdir, "fig_kg_epsilon_%s" % lang)
    fig.savefig(p1 + ".png", dpi=400, facecolor="white")
    fig.savefig(p1 + ".pdf", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75),
                             gridspec_kw=dict(width_ratios=[1.0, 1.15],
                                              wspace=0.30))
    panel_matrix(axes[0], rows)
    panel_band(axes[1], rows)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.165)
    p2 = os.path.join(outdir, "fig_kg_flips_%s" % lang)
    fig.savefig(p2 + ".png", dpi=400, facecolor="white")
    fig.savefig(p2 + ".pdf", facecolor="white")
    plt.close(fig)
    print("→", p1, p2)


def build_slide(lang, outdir):
    S.apply(lang)
    i18n.set_lang(lang)
    rows = load_rows()
    cases = by_case(rows)

    fig, axes = plt.subplots(1, 4, figsize=(12.4, 2.72),
                             gridspec_kw=dict(width_ratios=[1.55, 1.0, 0.95, 1.05],
                                              wspace=0.42))
    panel_traj(axes[0], cases, legend=False, tag="(a)")
    panel_ecdf(axes[1], rows, tag="(b)")
    panel_matrix(axes[2], rows, tag="(c)")
    panel_cases(axes[3], cases, tag="(d)")
    fig.subplots_adjust(left=0.048, right=0.992, top=0.885, bottom=0.175)
    p = os.path.join(outdir, "fig_kg_slide_%s" % lang)
    fig.savefig(p + ".png", dpi=300, facecolor="white")
    fig.savefig(p + ".pdf", facecolor="white")
    plt.close(fig)
    print("→", p)


def build_slide2(lang, outdir):
    """给 PPT 的 2x2 版：画布大、字号大，投影上各面板的字才够看。"""
    global FSC
    S.apply(lang)
    i18n.set_lang(lang)
    rows = load_rows()
    cases = by_case(rows)
    FSC = 1.55
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 4.9),
                             gridspec_kw=dict(wspace=0.22, hspace=0.52,
                                              left=0.062, right=0.988,
                                              top=0.925, bottom=0.105))
    panel_traj(axes[0][0], cases, legend=True, tag="(a)")
    panel_ecdf(axes[0][1], rows, tag="(b)")
    panel_matrix(axes[1][0], rows, tag="(c)")
    panel_cases(axes[1][1], cases, tag="(d)")
    FSC = 1.0
    p = os.path.join(outdir, "fig_kg_slide2_%s" % lang)
    fig.savefig(p + ".png", dpi=300, facecolor="white")
    fig.savefig(p + ".pdf", facecolor="white")
    plt.close(fig)
    print("→", p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="both", choices=("en", "zh", "both"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "runs", "figs"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for lang in (["en", "zh"] if a.lang == "both" else [a.lang]):
        build_report(lang, a.outdir)
        build_slide(lang, a.outdir)
        build_slide2(lang, a.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
