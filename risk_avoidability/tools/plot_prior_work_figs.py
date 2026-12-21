#!/usr/bin/env python
"""前期工作配图：摩擦圆、车辆能力、基于动作量的阶段划分、组合机动。

三张图：
  fig_prior_friction  摩擦圆与车辆能力矩形 → 可行域；椭圆（μx≠μy）情形
  fig_prior_phases    动作量平面上的预警/危险/不可规避三区；阶段轴与最晚反应点
  fig_prior_combo     组合机动：候选制动档位 → 接触时刻 → 所需横向量 → 摩擦圆校验

术语口径与正文一致：可规避（avoidable）、不可规避（Unavoidable）。
使用方法：
    python3 tools/plot_prior_work_figs.py --lang both
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Ellipse, Rectangle, Polygon  # noqa: E402

from experiments.viz import style as S, i18n  # noqa: E402
from experiments.viz.i18n import T  # noqa: E402

G = 9.81
MU = 0.85
R = MU * G              # 摩擦圆半径 8.34 m/s²
A_BRAKE = 8.0           # 车辆纵向制动上限（小型车）
A_LAT = 5.0             # 车辆横向加速上限
A_COMF, A_LAT_COMF = 3.0, 2.0

C_W = "#f2e3c3"         # 预警区
C_C = "#e8b27a"         # 危险区
C_U = "#d9a3a4"         # 不可规避区


def save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, name + i18n.suffix())
    for f in ("png", "pdf"):
        fig.savefig("%s.%s" % (base, f), dpi=330 if f == "png" else None)
    plt.close(fig)
    print("→", base)


def _clean(ax, xlabel, ylabel, title=None, fs=7.6):
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.set_ylabel(ylabel, fontsize=fs)
    if title:
        ax.set_title(title, fontsize=8.4, pad=4)
    ax.grid(True, lw=0.5, color=S.GRID, alpha=0.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color(S.INK)
        sp.set_linewidth(0.7)


# ---------------------------------------------------------------- 图 1 摩擦圆
def fig_friction(outdir):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.85),
                             gridspec_kw=dict(wspace=0.30))

    # (a) 摩擦圆本身
    ax = axes[0]
    th = np.linspace(0, 2 * np.pi, 400)
    ax.fill(np.append(R * np.cos(th), 0), np.append(R * np.sin(th), 0),
            color="#eef2f7", zorder=1)
    ax.plot(R * np.cos(th), R * np.sin(th), color=S.ACCENT2, lw=1.5, zorder=3)
    ax.plot([0, R], [0, 0], color=S.ACCENT2, lw=0.9, ls=(0, (4, 3)), zorder=3)
    ax.text(R * 0.50, -0.55, T("radius $\\mu g$ = %.2f" % R,
                               "半径 $\\mu g$ = %.2f" % R),
            color=S.ACCENT2, fontsize=6.8, ha="center", va="top")
    ax.annotate(T("adhesion not fully used\n$\\Phi<1$",
                  "附着未用满\n$\\Phi<1$"),
                xy=(-6.9, 2.7), xytext=(-9.2, 4.4), fontsize=6.0, ha="left",
                color=S.MUTED,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=S.MUTED))
    ax.annotate(T("boundary $\\Phi=1$", "边界 $\\Phi=1$"),
                xy=(R * np.cos(3.75), R * np.sin(3.75)),
                xytext=(-9.2, -6.6), fontsize=6.0, color=S.ACCENT2, ha="left",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=S.ACCENT2))
    ax.set_xlim(-9.4, 9.4)
    ax.set_ylim(-9.0, 9.0)
    ax.set_aspect("equal")
    ax.axhline(0, color=S.INK, lw=0.5)
    ax.axvline(0, color=S.INK, lw=0.5)
    _clean(ax, T("longitudinal $a_x$ (m/s$^2$)", "纵向加速度 $a_x$ (m/s$^2$)"),
           T("lateral $a_y$ (m/s$^2$)", "横向加速度 $a_y$ (m/s$^2$)"),
           T("(a) friction circle", "(a) 摩擦圆"))

    # (b) 圆 ∩ 车辆能力矩形 = 可行域
    ax = axes[1]
    ax.fill(np.append(R * np.cos(th), 0), np.append(R * np.sin(th), 0),
            color="#eef2f7", zorder=1)
    ax.add_patch(Rectangle((-A_BRAKE, -A_LAT), 2 * A_BRAKE, 2 * A_LAT,
                           facecolor="none", edgecolor=S.ACCENT, lw=1.1,
                           ls=(0, (4, 2.5)), zorder=4))
    # 交集
    verts = []
    for x in np.linspace(-A_BRAKE, A_BRAKE, 300):
        inside = x * x + A_LAT * A_LAT <= R * R
        verts.append((x, A_LAT if inside else np.sqrt(max(R * R - x * x, 0))))
    ys_up = np.array([v[1] for v in verts])
    xs = np.linspace(-A_BRAKE, A_BRAKE, 300)
    ax.fill(np.concatenate([xs, xs[::-1]]), np.concatenate([ys_up, -ys_up[::-1]]),
            color=S.ACCENT3, alpha=0.16, zorder=2)
    ax.plot(R * np.cos(th), R * np.sin(th), color=S.ACCENT2, lw=1.3, zorder=3)
    ax.text(0, 0, T("feasible region\n$\\mathcal{F}=\\mathcal{C}\\cap\\mathcal{R}$",
                    "可行域\n$\\mathcal{F}=\\mathcal{C}\\cap\\mathcal{R}$"),
            ha="center", va="center", fontsize=6.6, color=S.ACCENT3)
    ax.text(A_BRAKE - 0.2, A_LAT + 0.55,
            T("vehicle box %.1f / %.1f" % (A_BRAKE, A_LAT),
              "车辆能力 %.1f / %.1f" % (A_BRAKE, A_LAT)),
            ha="right", va="bottom", fontsize=6.2, color=S.ACCENT)
    ax.text(6.2, -7.6, T("$\\mu g$ = %.2f" % R, "$\\mu g$ = %.2f" % R),
            fontsize=6.4, color=S.ACCENT2, ha="center")
    ax.set_xlim(-9.4, 9.4)
    ax.set_ylim(-9.0, 9.0)
    ax.set_aspect("equal")
    ax.axhline(0, color=S.INK, lw=0.5)
    ax.axvline(0, color=S.INK, lw=0.5)
    _clean(ax, T("longitudinal $a_x$ (m/s$^2$)", "纵向加速度 $a_x$ (m/s$^2$)"),
           T("lateral $a_y$ (m/s$^2$)", "横向加速度 $a_y$ (m/s$^2$)"),
           T("(b) capability box clips the circle", "(b) 能力矩形截断摩擦圆"))

    # (c) μx ≠ μy → 椭圆
    ax = axes[2]
    mux, muy = 0.85, 0.55
    ax.fill(np.append(R * np.cos(th), 0), np.append(R * np.sin(th), 0),
            color="#eef2f7", zorder=1)
    ax.plot(R * np.cos(th), R * np.sin(th), color=S.ACCENT2, lw=1.2,
            ls=(0, (4, 2.5)), zorder=3)
    e = Ellipse((0, 0), 2 * mux * G, 2 * muy * G, facecolor="none",
                edgecolor=S.ACCENT4, lw=1.5, zorder=4)
    ax.add_patch(e)
    ax.add_patch(Rectangle((-A_BRAKE, -A_LAT), 2 * A_BRAKE, 2 * A_LAT,
                           facecolor="none", edgecolor=S.ACCENT, lw=0.9,
                           ls=(0, (2, 2)), zorder=5))
    ax.text(0.4, 6.7, T("ellipse: $\\mu_x\\neq\\mu_y$",
                        "椭圆：$\\mu_x\\neq\\mu_y$"),
            fontsize=6.4, color=S.ACCENT4, ha="center")
    ax.text(-9.2, 8.65, T("circle: $\\mu_x=\\mu_y$", "圆：$\\mu_x=\\mu_y$"),
            fontsize=6.2, color=S.ACCENT2, ha="left")
    ax.set_xlim(-9.4, 9.4)
    ax.set_ylim(-9.0, 9.0)
    ax.set_aspect("equal")
    ax.axhline(0, color=S.INK, lw=0.5)
    ax.axvline(0, color=S.INK, lw=0.5)
    _clean(ax, T("longitudinal $a_x$ (m/s$^2$)", "纵向加速度 $a_x$ (m/s$^2$)"),
           T("lateral $a_y$ (m/s$^2$)", "横向加速度 $a_y$ (m/s$^2$)"),
           T("(c) anisotropic adhesion", "(c) 纵横异性的附着"))

    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.16)
    save(fig, outdir, "fig_prior_friction")


# ---------------------------------------------------------------- 图 2 阶段
def fig_phases(outdir):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.95),
                             gridspec_kw=dict(width_ratios=[1.0, 1.30],
                                              wspace=0.26))

    # (a) 用量平面上的三区
    ax = axes[0]
    x = np.linspace(0, R, 400)
    y = np.sqrt(np.maximum(R * R - x * x, 0))
    ax.fill_between(x, y, 9.0, color=C_U, alpha=0.72, lw=0, zorder=1)
    ax.fill_between(x, 0, y, color=C_C, alpha=0.62, lw=0, zorder=2)
    ax.add_patch(Rectangle((0, 0), A_COMF, A_LAT_COMF, facecolor=C_W,
                           edgecolor="none", zorder=3))
    ax.plot(R * np.cos(np.linspace(0, np.pi / 2, 200)),
            R * np.sin(np.linspace(0, np.pi / 2, 200)),
            color=S.ACCENT2, lw=1.4, zorder=5)
    ax.plot([A_BRAKE, A_BRAKE], [0, A_LAT], color=S.ACCENT, lw=0.9,
            ls=(0, (4, 2.5)), zorder=6)
    ax.plot([0, A_BRAKE], [A_LAT, A_LAT], color=S.ACCENT, lw=0.9,
            ls=(0, (4, 2.5)), zorder=6)
    ax.plot([A_COMF, A_COMF], [0, A_LAT_COMF], color=S.ACCENT4, lw=0.8,
            ls=(0, (2, 2)), zorder=6)
    ax.plot([0, A_COMF], [A_LAT_COMF, A_LAT_COMF], color=S.ACCENT4, lw=0.8,
            ls=(0, (2, 2)), zorder=6)
    ax.text(0.45, 0.55, T("W", "W"), fontsize=7.4,
            color="#7a5a12", fontweight="bold")
    ax.text(5.45, 1.05, T("C", "C"), fontsize=7.4,
            color="#8a3a10", fontweight="bold")
    ax.text(2.1, 7.0, T("U", "U"), fontsize=7.4,
            color="#7a1c1f", fontweight="bold")
    ax.text(A_BRAKE + 0.15, A_LAT + 0.30, T("capability $b$", "能力上限 $b$"),
            fontsize=6.0, color=S.ACCENT, ha="left")
    ax.text(A_COMF + 0.15, A_LAT_COMF + 0.30, T("comfort $c$", "日常水平 $c$"),
            fontsize=6.0, color=S.ACCENT4, ha="left")
    ax.text(7.6, 8.5, T("$\\Phi=1$", "$\\Phi=1$"), fontsize=6.2,
            color=S.ACCENT2, ha="center")
    ax.set_xlim(0, 9.4)
    ax.set_ylim(0, 9.0)
    ax.set_aspect("equal")
    _clean(ax, T("required braking $|a_x|$ (m/s$^2$)", "所需制动 $|a_x|$ (m/s$^2$)"),
           T("required lateral $|a_y|$ (m/s$^2$)", "所需横移 $|a_y|$ (m/s$^2$)"),
           T("(a) three regions in the effort plane", "(a) 动作量平面上的三个区域"))

    # (b) 阶段轴
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 0.955, T("(b) phases along the effort axis",
                          "(b) 动作量轴上的阶段划分"),
            fontsize=8.4, va="center")

    bands = [(0.00, 0.30, C_W, T("Safe / Warning", "安全 / 预警"),
              T("$r\\leq c$", "$r\\leq c$")),
             (0.30, 0.62, C_C, T("Critical", "危险"),
              T("$c<r\\leq b$", "$c<r\\leq b$")),
             (0.62, 0.90, C_U, T("Unavoidable", "不可规避"),
              T("$r>b$", "$r>b$")),
             (0.90, 1.00, "#cfd6de", T("Impact", "已接触"), T("", ""))]
    for x0, x1, c, lab, cond in bands:
        ax.add_patch(Rectangle((x0, 0.60), x1 - x0, 0.20, facecolor=c,
                               edgecolor="white", lw=1.4))
        ax.text(0.5 * (x0 + x1), 0.715, lab, ha="center", va="center",
                fontsize=7.0, color=S.INK, fontweight="bold")
        if cond:
            ax.text(0.5 * (x0 + x1), 0.645, cond, ha="center", va="center",
                    fontsize=6.0, color=S.MUTED)
    ax.annotate("", xy=(0.30, 0.585), xytext=(0.30, 0.435),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=S.ACCENT4))
    ax.text(0.315, 0.50, T("comfort threshold $c$", "日常水平阈值 $c$"),
            fontsize=6.0, color=S.ACCENT4, va="center")
    ax.annotate("", xy=(0.62, 0.585), xytext=(0.62, 0.435),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=S.ACCENT2))
    ax.text(0.635, 0.50, T("capability threshold $b$ (friction circle)",
                           "能力上限 $b$（摩擦圆给出）"),
            fontsize=6.0, color=S.ACCENT2, va="center")
    ax.annotate(T("last reaction point", "最晚反应点"),
                xy=(0.62, 0.805), xytext=(0.60, 0.885), fontsize=6.2,
                color=S.INK, ha="right", va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=S.INK))
    ax.annotate(T("effort $r$ grows", "所需动作量 $r$ 增大"),
                xy=(0.02, 0.70), xytext=(0.03, 0.40), fontsize=6.0,
                color=S.MUTED, ha="left",
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=S.MUTED))
    ax.text(0.0, 0.30, T("$r\\leq c$: routine braking suffices.",
                         "$r\\leq c$：日常制动即可。"),
            fontsize=6.2, color=S.INK, va="center")
    ax.text(0.0, 0.21, T("$c<r\\leq b$: evasive action still exists, "
                         "but it must be executed at the limit.",
                         "$c<r\\leq b$：仍需全力机动，但能力之内仍存在可执行的动作。"),
            fontsize=6.2, color=S.INK, va="center")
    ax.text(0.0, 0.12, T("$r>b$: no single manoeuvre avoids contact.",
                         "$r>b$：任何单一机动都无法避免接触。"),
            fontsize=6.2, color=S.INK, va="center")
    ax.text(0.0, 0.03, T("The threshold $b$ follows from the friction circle at the "
                         "longitudinal usage, not from a fixed rule.",
                         "阈值 $b$ 由当前纵向用量下的摩擦圆给出，不是一条固定规则。"),
            fontsize=6.0, color=S.MUTED, va="center")

    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.13)
    save(fig, outdir, "fig_prior_phases")


# ---------------------------------------------------------------- 图 3 组合机动
def fig_combo(outdir):
    v, dist, w_clr, t_r = 13.9, 25.0, 2.6, 0.7
    caps = np.array([0.15, 0.30, 0.45, 0.55, 0.70, 0.85, 1.00])
    ax_cand = caps * A_BRAKE

    def contact_time(a):
        if a <= 0:
            return dist / v
        disc = v * v - 2 * a * dist
        if disc < 0:
            return np.inf
        return (v - np.sqrt(disc)) / a

    T_ = np.array([contact_time(a) for a in ax_cand])
    finite = np.isfinite(T_)
    ay = np.full(len(ax_cand), np.nan)
    ay[finite] = 2 * w_clr / np.maximum(T_[finite] - t_r, 0.15) ** 2
    phi = np.full(len(ax_cand), np.nan)
    phi[finite] = (ax_cand[finite] / R) ** 2 + (ay[finite] / R) ** 2
    ok = finite & (phi <= 1.0) & (ay <= A_LAT)
    # 纯制动即可的档位：停得住，不需要横移
    stop = ~finite

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.95),
                             gridspec_kw=dict(wspace=0.34))

    # (a) 制动档位 → 接触时刻 → 所需横向量
    ax = axes[0]
    xf = ax_cand[finite]
    ax.plot(xf, T_[finite], "-o", color=S.ACCENT, lw=1.3, ms=3.6,
            label=T("contact time $T(a_x)$", "接触时刻 $T(a_x)$"))
    ax.axvspan(xf.max(), 8.6, color="#cfd6de", alpha=0.45, lw=0)
    ax.text(0.5 * (xf.max() + 8.6), 3.75,
            T("stops before\ncontact", "停得住，\n无接触"),
            fontsize=5.9, color=S.MUTED, ha="center", va="center")
    ax.axhline(t_r, color=S.MUTED, lw=0.8, ls=(0, (3, 2)))
    ax.text(0.25, t_r + 0.07, T("reaction time $t_r$", "反应时间 $t_r$"),
            fontsize=5.9, color=S.MUTED)
    ax.set_xlabel(T("braking level $a_x$ (m/s$^2$)", "制动档位 $a_x$ (m/s$^2$)"),
                  fontsize=7.6)
    ax.set_ylabel(T("$T$ (s)", "$T$ (s)"), fontsize=7.6, color=S.ACCENT)
    ax.set_ylim(0, 4.2)
    ax.set_xlim(0, 8.6)
    ax.grid(True, lw=0.5, color=S.GRID, alpha=0.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color(S.INK)
        sp.set_linewidth(0.7)
    ax2 = ax.twinx()
    ax2.plot(xf, ay[finite], "-s", color=S.ACCENT3, lw=1.3, ms=3.2,
             label=T("lateral need $a_y$", "所需横向量 $a_y$"))
    ax2.set_ylabel(T("$a_y$ (m/s$^2$)", "$a_y$ (m/s$^2$)"), fontsize=7.6,
                   color=S.ACCENT3)
    ax2.set_ylim(0, 7.2)
    ax2.tick_params(labelsize=7.4)
    for sp in ax2.spines.values():
        sp.set_color(S.INK)
        sp.set_linewidth(0.7)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.2,
              frameon=False, bbox_to_anchor=(0.01, 0.99))
    ax.set_title(T("(a) braking lengthens contact time and lowers the lateral need",
                   "(a) 制动延长接触时间、降低横向需求"), fontsize=8.0, pad=4)

    # (b) 摩擦圆平面上的候选点
    ax = axes[1]
    th = np.linspace(0, np.pi / 2, 200)
    ax.fill_between(R * np.cos(th), 0, R * np.sin(th), color="#eef2f7", zorder=1)
    ax.plot(R * np.cos(th), R * np.sin(th), color=S.ACCENT2, lw=1.4, zorder=3)
    ax.add_patch(Rectangle((0, 0), A_BRAKE, A_LAT, facecolor="none",
                           edgecolor=S.ACCENT, lw=0.9, ls=(0, (4, 2.5)),
                           zorder=4))
    ax.text(A_BRAKE - 0.2, A_LAT + 0.55, T("lateral cap %.1f" % A_LAT,
                                           "横向上限 %.1f" % A_LAT),
            fontsize=5.9, color=S.ACCENT, ha="right", va="bottom")
    for i in range(len(ax_cand)):
        if stop[i]:
            ax.plot(ax_cand[i], 0, "s", color=S.MUTED, ms=4.2, zorder=6)
            continue
        col = S.ACCENT3 if ok[i] else S.PHASE_COLORS["occurrence"]
        ax.plot(ax_cand[i], ay[i], "o", ms=4.4, zorder=6,
                markerfacecolor=col if ok[i] else "white",
                markeredgecolor=col)
        ax.plot([ax_cand[i], ax_cand[i]], [0, ay[i]], color=col,
                lw=0.5, ls=(0, (2, 2)), zorder=5)
    if ok.any():
        idx = np.where(ok)[0]
        b = int(idx[np.argmin(ay[idx])])
        ax.annotate(T("least lateral: %.2f + %.2f, $\\Phi$=%.2f"
                      % (ax_cand[b], ay[b], phi[b]),
                      "最省横向：%.2f + %.2f，$\\Phi$=%.2f"
                      % (ax_cand[b], ay[b], phi[b])),
                    xy=(ax_cand[b], ay[b]),
                    xytext=(ax_cand[b] - 2.6, ay[b] + 1.6),
                    fontsize=6.1, color=S.ACCENT3,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=S.ACCENT3))
    ax.plot([], [], "o", ms=4.2, color=S.ACCENT3,
            label=T("$\\Phi\\leq1$ (certifiable)", "$\\Phi\\leq1$（可证）"))
    ax.plot([], [], "o", ms=4.2, markerfacecolor="white",
            markeredgecolor=S.PHASE_COLORS["occurrence"],
            label=T("$\\Phi>1$ (unavoidable)", "$\\Phi>1$（不可规避）"))
    ax.plot([], [], "s", ms=4.2, color=S.MUTED,
            label=T("pure braking suffices", "纯制动即可"))
    ax.legend(loc="upper right", fontsize=5.8, frameon=False,
              handletextpad=0.4, borderpad=0.2)
    ax.set_xlim(0, 9.0)
    ax.set_ylim(0, 9.0)
    ax.set_aspect("equal")
    ax.set_xlabel(T("$a_x$ (m/s$^2$)", "$a_x$ (m/s$^2$)"), fontsize=7.6)
    ax.set_ylabel(T("$a_y$ (m/s$^2$)", "$a_y$ (m/s$^2$)"), fontsize=7.6)
    ax.grid(True, lw=0.5, color=S.GRID, alpha=0.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color(S.INK)
        sp.set_linewidth(0.7)
    ax.set_title(T("(b) candidate combined manoeuvres in the adhesion plane",
                   "(b) 附着平面上的候选组合机动"), fontsize=8.0, pad=4)

    fig.subplots_adjust(left=0.085, right=0.91, top=0.85, bottom=0.16)
    save(fig, outdir, "fig_prior_combo")
    return dict(ax=ax_cand.tolist(), ay=ay.tolist(), phi=phi.tolist(),
                T=[None if not np.isfinite(t) else float(t) for t in T_])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(ROOT, "runs", "figs"))
    ap.add_argument("--lang", default="both", choices=("en", "zh", "both"))
    a = ap.parse_args()
    for lang in (("en", "zh") if a.lang == "both" else (a.lang,)):
        S.apply(lang)
        i18n.set_lang(lang)
        fig_friction(a.outdir)
        fig_phases(a.outdir)
        info = fig_combo(a.outdir)
        print("   combo:", info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
