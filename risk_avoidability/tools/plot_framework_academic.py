#!/usr/bin/env python
"""总体框架图（学术版，替代 fig_framework）。

版式对照 GA2AD Fig.1（reference paper/ 下）：**直角块、细实线边框、虚线分组框、
细黑箭头、a/b/c/d 角标**，每个分区都有真实图形而不是纯文字框。刻意不用圆角、
渐变、阴影、图标圆圈——这些是上一版被指为"AI 模板味"的来源。

与旧版的差别
------------
1. 画布按**刊印尺寸**给（7.6 in 宽），字号 5–7 pt，直接按最终比例排版；
   旧版画在 14 in 上，插进 6.5 in 的正文后所有字缩成 3 pt。
2. 六个阶段走蛇形（上行左→右、下行右→左），闭环箭头短，不需要跨整幅的长线。
3. 底部三块 (b)(c)(d) 的宽度按内容分配，不再平均分。

用法
----
    python tools/plot_framework_academic.py --lang both
    python tools/plot_framework_academic.py --lang zh --scale 1.8   # 放大给 PPT

产物：runs/figs/fig_framework_v2_{zh,en}.{png,pdf}
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

from experiments.viz import style as S, i18n  # noqa: E402
from experiments.viz.i18n import T  # noqa: E402

BASE_W, BASE_H = 8.6, 6.9

# 功能分区：极浅底色 + 深边框，灰度打印可区分
FILL = {
    "input": "#f2f5f8",
    "predict": "#eff5f1",
    "solve": "#fbf3ea",
    "repr": "#f3f1f8",
    "decide": "#fbefef",
    "kg": "#f7f4ea",
}
EDGE = {
    "input": "#7d97ad",
    "predict": "#71967f",
    "solve": "#b98b62",
    "repr": "#8c7ea8",
    "decide": "#b07d84",
    "kg": "#a89566",
}


class Canvas:
    """把坐标、字号、线宽统一乘以 scale，保证放大后观感不变。"""

    def __init__(self, fig):
        self.fig = fig
        self.ax = fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        for sp in self.ax.spines.values():
            sp.set_visible(False)
        self.s = 1.0

    # ---------------------------------------------------------------- 基元
    def panel(self, x0, y0, x1, y1, tag, title):
        ax = self.ax
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none",
                               edgecolor="#c9ced5", linewidth=0.65,
                               linestyle=(0, (4, 2)), zorder=1))
        ax.text(x0 + 0.008, y1 - 0.012, tag, ha="left", va="top",
                fontsize=8.4 * self.s, fontweight="bold", color=S.INK, zorder=20)
        ax.text(x0 + 0.026, y1 - 0.012, title, ha="left", va="top",
                fontsize=6.5 * self.s, color="#3d444c", zorder=20)

    def box(self, cx, cy, w, h, title, lines, kind, fs_title=6.5, fs_body=5.35):
        ax = self.ax
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h,
                               facecolor=FILL[kind], edgecolor=EDGE[kind],
                               linewidth=0.8, zorder=4))
        ax.text(cx, cy + 0.036, title, ha="center", va="center",
                fontsize=fs_title * self.s, fontweight="bold", color=S.INK,
                zorder=6)
        ax.text(cx, cy + 0.012, "\n".join(lines), ha="center",
                va="top", fontsize=fs_body * self.s, color="#333a42",
                linespacing=1.32, zorder=6)
        return (cx - w / 2, cy - h / 2, w, h)

    def arrow(self, p0, p1, label=None, ls="-", color=None, lw=0.75,
              rad=0.0, fs=4.9, label_at=0.5, label_dy=0.008, zorder=9):
        ax = self.ax
        color = color or S.INK
        ax.annotate("", xy=p1, xytext=p0, zorder=zorder,
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=lw,
                                    linestyle=ls, shrinkA=0.5, shrinkB=1.0,
                                    mutation_scale=5.5,
                                    connectionstyle="arc3,rad=%g" % rad))
        if label:
            mx = p0[0] + (p1[0] - p0[0]) * label_at
            my = p0[1] + (p1[1] - p0[1]) * label_at + label_dy
            ax.text(mx, my, label, ha="center", va="bottom", fontsize=fs * self.s,
                    color="#3d444c", zorder=zorder + 1,
                    bbox=dict(boxstyle="square,pad=0.12", facecolor="white",
                              edgecolor="none", alpha=0.92))

    def elbow(self, pts, label=None, label_at=None, ls="-", color=None, lw=0.75):
        ax = self.ax
        color = color or S.INK
        for i in range(len(pts) - 2):
            ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                    color=color, lw=lw, ls=ls, zorder=7, solid_capstyle="butt")
        ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=8,
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=lw,
                                    linestyle=ls, shrinkA=0.0, shrinkB=0.8,
                                    mutation_scale=5.5))
        if label and label_at:
            ax.text(label_at[0], label_at[1], label, ha="center", va="bottom",
                    fontsize=4.9 * self.s, color=color, zorder=10,
                    bbox=dict(boxstyle="square,pad=0.12", facecolor="white",
                              edgecolor="none", alpha=0.94))


# ------------------------------------------------------------------ 各分区

def panel_a(cv):
    """六阶段闭环：上行左→右、下行右→左，闭环线短。"""
    cv.panel(0.012, 0.548, 0.988, 0.988, "a",
             T("Closed-loop pipeline: six stages, one solver",
               "闭环处理链路：六个阶段，一个求解器"))
    W, H = 0.238, 0.135
    y1, y2 = 0.868, 0.700
    xs = [0.148, 0.500, 0.852]

    b1 = cv.box(xs[0], y1, W, H,
                T("① Scene input", "① 多源场景输入"),
                [T("LevelX tracks · lanelet map", "LevelX 轨迹 · lanelet 地图"),
                 T("ego state · visibility set", "主车状态 · 可见性集合")],
                "input")
    b2 = cv.box(xs[1], y1, W, H,
                T("② Multi-modal prediction (QTP)", "② 多模态轨迹预测（QTP）"),
                [T("dilated TCN + cross-attention", "膨胀 TCN + 交叉注意力"),
                 T("$K$ modes $(\\mu_k,\\Sigma_k,\\pi_k)$ + $p_u$",
                   "$K$ 模态 $(\\mu_k,\\Sigma_k,\\pi_k)$ + $p_u$")],
                "predict")
    b3 = cv.box(xs[2], y1, W, H,
                T("③ Conformal region calibration", "③ 共形预测区域校准"),
                [T("split conformal, coverage $\\geq 1-\\alpha$",
                   "分裂共形，覆盖率 $\\geq 1-\\alpha$"),
                 T("radius $\\hat q_t\\rightarrow$ covariance $\\Sigma^{\\rm cal}$",
                   "半径 $\\hat q_t\\rightarrow$ 协方差 $\\Sigma^{\\rm cal}$")],
                "predict")
    b4 = cv.box(xs[2], y2, W, H,
                T("④ Avoidability solving", "④ 可规避性求解"),
                [T("$\\mathcal{U}_c\\subseteq\\mathcal{U}_e$; for each $u$ get $P_{\\rm hit}(u)$",
                   "$\\mathcal{U}_c\\subseteq\\mathcal{U}_e$；逐个 $u$ 求 $P_{\\rm hit}(u)$"),
                 T("$P_{\\rm hit}(u)\\leq\\varepsilon\\Rightarrow A_c,A_e$",
                   "$P_{\\rm hit}(u)\\leq\\varepsilon\\Rightarrow A_c,A_e$")],
                "solve")
    b5 = cv.box(xs[1], y2, W, H,
                T("⑤ Spatio-temporal risk", "⑤ 风险的时空表征"),
                [T("guaranteed field $A(x)$ · worst-case slice",
                   "可保证场 $A(x)$ · 最坏切片"),
                 T("LRP · TAI · danger envelope", "最晚响应点 · 时间可规避指数")],
                "repr")
    b6 = cv.box(xs[0], y2, W, H,
                T("⑥ Decision & verification", "⑥ 决策与可执行验证"),
                [T("phase $\\rightarrow$ action cascade · MPC", "相态 $\\rightarrow$ 动作级联 · MPC"),
                 T("Executable-LRP probe · state write-back",
                   "可执行 LRP 探针 · 状态回写")],
                "decide")

    def r(b):
        return (b[0] + b[2], b[1] + b[3] / 2)

    def l(b):
        return (b[0], b[1] + b[3] / 2)

    def t(b):
        return (b[0] + b[2] / 2, b[1] + b[3])

    def bt(b):
        return (b[0] + b[2] / 2, b[1])

    cv.arrow(r(b1), l(b2), T("histories + map", "历史轨迹 + 地图"))
    cv.arrow(r(b2), l(b3), T("modes + $p_u$", "模态 + $p_u$"))
    cv.arrow((xs[2], y1 - H / 2), (xs[2], y2 + H / 2),
             T("$\\Sigma^{\\rm cal}$", "$\\Sigma^{\\rm cal}$"))
    cv.arrow(l(b4), r(b5), T("$A_c,A_e,P_{\\rm hit0}$", "$A_c,A_e,P_{\\rm hit0}$"))
    cv.arrow(l(b5), r(b6), T("$t_{\\rm LRP}$, phase", "$t_{\\rm LRP}$、相态"))
    # 闭环：沿左侧留白绕上去，不穿过 ⑥
    xb = 0.020
    cv.elbow([(xs[0], y2 - H / 2), (xs[0], 0.588), (xb, 0.588), (xb, y1),
              (xs[0] - W / 2, y1)])
    cv.ax.text(0.090, 0.591,
               T("control $(a,\\delta)$ · next frame", "控制量 $(a,\\delta)$ · 下一帧"),
               fontsize=4.6 * cv.s, color=S.INK, ha="center", va="center",
               zorder=12,
               bbox=dict(boxstyle="square,pad=0.12", facecolor="white",
                         edgecolor="none", alpha=0.95))
    # ε 支路：从 (b) 上来
    cv.elbow([(0.215, 0.548), (0.215, 0.518), (xs[2], 0.518),
              (xs[2], y2 - H / 2)],
             T("$\\varepsilon_{\\rm eff}(t)$ from the KG branch (b)",
               "由知识图谱支路 (b) 给出 $\\varepsilon_{\\rm eff}(t)$"),
             label_at=(0.60, 0.520), color=S.ACCENT2, ls=(0, (3, 2)))
    return b1, b4


def panel_b(cv):
    """知识图谱：两条独立通道——事件族→预算，语义边→边界。

    本轮的真实改动在于新增了**边界通道**（语义边携带方向/车道/可达性，与
    物理制动距离比较，独立于 ε 否决"安全"）；事件族四族里仍只有拓扑/关系两
    族在触发，遮挡族默认离线关闭、度量族因帧对齐问题未触发，且即便触发也只
    影响预算、不影响边界——这里如实标出触发状态，不把两条通道的贡献混在
    一起声称成"知识图谱有效"。
    """
    x0, y0, x1, y1 = 0.012, 0.012, 0.360, 0.512
    cv.panel(x0, y0, x1, y1, "b",
             T("Temporal KG: two independent channels",
               "时序知识图谱：两条独立通道"))

    # 四个快照
    base = np.array([[0.0, 0.030], [-0.021, -0.004], [0.021, -0.006], [0.0, -0.034]])
    cx = [0.062, 0.140, 0.218, 0.296]
    cy = 0.432
    names = ["$e$", "$n_1$", "$n_2$", "$n_3$"]
    for i, x in enumerate(cx):
        cv.ax.add_patch(Rectangle((x - 0.033, cy - 0.048), 0.066, 0.096,
                                  facecolor="white", edgecolor="#cdd3da",
                                  linewidth=0.6, zorder=3))
        pos = base * 1.0
        edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
        if i >= 1:
            edges.append((0, 3))
        for (p, q) in edges:
            hot = (p, q) == (0, 3) and i >= 2
            cv.ax.plot([x + pos[p, 0], x + pos[q, 0]],
                       [cy + pos[p, 1], cy + pos[q, 1]],
                       color=S.ACCENT2 if hot else "#b6ab8c",
                       lw=1.0 if hot else 0.55, zorder=4)
        for j, p in enumerate(pos):
            cv.ax.add_patch(Circle((x + p[0], cy + p[1]), 0.0062,
                                   facecolor=S.EGO_COLOR if j == 0 else "#e8ebee",
                                   edgecolor="#6d747c", linewidth=0.5, zorder=5))
            cv.ax.text(x + p[0], cy + p[1], names[j], ha="center", va="center",
                       fontsize=3.6 * cv.s, color=S.INK, zorder=6)
        cv.ax.text(x, cy - 0.058, "$T_%d$" % (i + 1), ha="center", va="center",
                   fontsize=5.0 * cv.s, color=S.INK)
        if i < 3:
            cv.ax.annotate("", xy=(cx[i + 1] - 0.035, cy), xytext=(x + 0.035, cy),
                           arrowprops=dict(arrowstyle="-|>", color="#6d747c",
                                           lw=0.5, mutation_scale=4.0))

    # 事件族与各自的触发条件。实线表示在当前数据中确实触发，虚线表示需要
    # 额外的信息源（可见性集合 / 真值残差）才可能触发——两类分开画，避免把
    # "依赖其它输入"读成"机制无效"。
    cv.ax.text(x0 + 0.010, 0.336,
               T("four event families (solid: fires; dashed: needs extra input)",
                 "四族事件（实线：在当前数据中触发；虚线：需额外输入）"),
               fontsize=4.7 * cv.s, color="#333a42", ha="left", va="center")
    evs = [(T("topology · relation (weak)", "拓扑 · 关系（弱）"), True),
           (T("occlusion reveal (medium)", "遮挡揭示（中）"), False),
           (T("realised error jump (strong)", "误差突变（强）"), False),
           (T("type flip $\\Rightarrow$ re-classify", "类型翻转 $\\Rightarrow$ 重分类"), True)]
    EV_Y0, EV_DY = 0.312, 0.0215
    for k, (name, fired) in enumerate(evs):
        yy = EV_Y0 - k * EV_DY
        col = S.ACCENT4 if fired else "#aab0b7"
        cv.ax.plot([x0 + 0.014, x0 + 0.026], [yy, yy], color=col,
                   lw=1.5 if fired else 0.9,
                   ls="-" if fired else (0, (2, 2)))
        cv.ax.text(x0 + 0.032, yy, name, fontsize=4.6 * cv.s, va="center",
                   color="#333a42" if fired else "#8b9299")
    EV_LAST = EV_Y0 - 3 * EV_DY

    # 两条独立通道：左 = 预算（事件族的作用范围），右 = 边界（本轮新增，
    # 与事件族无关）。并排放置是为了让读者一眼看出两者互不包含。
    chan_top = EV_LAST - 0.050
    chan_h = chan_top - (y0 + 0.052)
    gap = 0.016
    cw = (x1 - x0 - 0.028 - gap) / 2.0
    lx0 = x0 + 0.014
    rx0 = lx0 + cw + gap
    cv.ax.text(lx0, chan_top + 0.010,
               T("budget channel (event families)", "预算通道（事件族）"),
               fontsize=4.1 * cv.s, color="#333a42", ha="left", va="bottom",
               fontweight="bold")
    cv.ax.text(rx0, chan_top + 0.010,
               T("boundary channel", "边界通道"),
               fontsize=4.1 * cv.s, color=S.ACCENT2, ha="left", va="bottom",
               fontweight="bold")

    # 左：ε_eff 曲线（预算通道）
    axe = cv.fig.add_axes([lx0 + 0.006, y0 + 0.038, cw - 0.010, chan_h - 0.004])
    t = np.linspace(0, 1, 300)
    ev = (0.05 + 0.80 * np.exp(-((t - 0.28) / 0.075) ** 2)
          + 0.95 * np.exp(-((t - 0.62) / 0.055) ** 2)
          + 0.55 * np.exp(-((t - 0.86) / 0.05) ** 2))
    ev = np.clip(ev, 0, 1.3) / 1.3
    eps0, floor = 0.05, 0.01
    eff = np.maximum(floor, eps0 - 0.040 * ev)
    axe.fill_between(t, eps0, eps0 + 0.009 * ev, color="#cbb98c", alpha=0.45,
                     linewidth=0)
    axe.plot(t, eff, color=S.ACCENT4, lw=1.0)
    axe.axhline(eps0, color="#6d747c", lw=0.5, ls=(0, (4, 3)))
    axe.axhline(floor, color="#6d747c", lw=0.5, ls=(0, (1, 2)))
    axe.text(0.97, eps0 + 0.0022, "$\\varepsilon_0$", fontsize=3.9 * cv.s,
             ha="right", va="bottom", color="#4b5259")
    axe.set_xlim(0, 1)
    axe.set_ylim(0, 0.060)
    axe.set_xticks([])
    axe.set_yticks([0.0, 0.05])
    axe.tick_params(labelsize=3.4 * cv.s, length=1.2, width=0.5, pad=1.0)
    axe.set_ylabel("$\\varepsilon_{\\rm eff}$", fontsize=4.3 * cv.s, labelpad=1.0)
    for sp in ("top", "right"):
        axe.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        axe.spines[sp].set_linewidth(0.5)

    # 右：车道感知面间距 vs 制动距离（边界通道）—— 语义边携带方向/车道/
    # 可达性，只有横向重叠的边才算面间距，越过 d_LRP 即否决 safe，与 ε 无关。
    axg = cv.fig.add_axes([rx0 + 0.006, y0 + 0.038, cw - 0.010, chan_h - 0.004])
    tt = np.linspace(0, 1, 200)
    gap_m = 9.0 - 7.6 * tt
    d_lrp = 0.6 + 0.9 * tt + 3.2 * np.clip(tt - 0.55, 0, None) ** 1.4
    axg.plot(tt, gap_m, color=S.ACCENT, lw=1.0,
             label=T("lane-aware gap", "车道感知面间距"))
    axg.plot(tt, d_lrp, color=S.ACCENT2, lw=1.0, ls=(0, (3, 2)),
             label="$d_{\\rm LRP}$")
    cross = np.argmax(gap_m <= d_lrp)
    if gap_m[cross] <= d_lrp[cross]:
        axg.axvspan(tt[cross], 1.0, color="#e7b3a0", alpha=0.45, lw=0)
    axg.set_xlim(0, 1)
    axg.set_ylim(0, 9.5)
    axg.set_xticks([])
    axg.set_yticks([0, 9])
    axg.tick_params(labelsize=3.4 * cv.s, length=1.2, width=0.5, pad=1.0)
    axg.set_ylabel(T("gap (m)", "面间距 (m)"), fontsize=4.0 * cv.s, labelpad=1.0)
    for sp in ("top", "right"):
        axg.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        axg.spines[sp].set_linewidth(0.5)
    axg.legend(loc="upper right", fontsize=3.1 * cv.s, handlelength=1.1,
               borderpad=0.15, labelspacing=0.15, framealpha=0.85)

    cv.ax.text(x0 + 0.012, y0 + 0.008,
               T("budget: tighten 0.4 s / relax 2.5 s;  boundary: direction · lane · "
                 "reachability, vetoes \"safe\" independently of $\\varepsilon$",
                 "预算：收紧 0.4 s／回弹 2.5 s；边界：方向·车道·可达性，独立于 $\\varepsilon$ 否决安全"),
               fontsize=3.5 * cv.s, color="#4b5259", ha="left", va="bottom")
    return axe, axg


def panel_c(cv):
    """可规避性求解：动作扇面 → 控制空间 → 两个水平。"""
    x0, y0, x1, y1 = 0.372, 0.012, 0.676, 0.512
    cv.panel(x0, y0, x1, y1, "c",
             T("Avoidability solving: from actions to two levels",
               "可规避性求解：动作集 $\\rightarrow$ 控制空间 $\\rightarrow$ 两个水平"))

    # ---- 上左：俯视动作扇面
    axa = cv.fig.add_axes([x0 + 0.014, 0.322, 0.146, 0.150])
    axa.set_xlim(-6, 30)
    axa.set_ylim(-6.5, 7.5)
    axa.set_xticks([])
    axa.set_yticks([])
    for sp in axa.spines.values():
        sp.set_visible(False)
    for yy in (-4.0, 0.0, 4.0):
        axa.plot([-6, 30], [yy, yy], color="#d3d8dd", lw=0.6)
    axa.add_patch(Rectangle((13.5, -1.0), 4.4, 2.0, facecolor=S.OTHER_COLOR,
                            edgecolor=S.OTHER_EDGE, lw=0.55, zorder=4))
    axa.add_patch(Rectangle((-2.0, -1.0), 4.0, 2.0, facecolor=S.EGO_COLOR,
                            edgecolor=S.EGO_EDGE, lw=0.55, zorder=5))
    for yl, col in ((4.0, S.ACCENT3), (0.0, S.ACCENT3), (-4.0, S.ACCENT2)):
        xs = np.linspace(2, 27, 60)
        ys = np.tanh((xs - 2) / 7.5) * yl
        axa.plot(xs, ys, color=col, lw=0.8, ls=(0, (5, 2)) if col == S.ACCENT2 else "-",
                 zorder=3)
    axa.text(14.2, 2.4, T("other", "他车"), fontsize=4.2 * cv.s, ha="left",
             color="#2f3a42")
    axa.text(-5.6, 6.6, T("candidate actions", "候选动作"), fontsize=4.4 * cv.s,
             color="#333a42", ha="left")
    axa.plot([-5.4, -2.4], [-6.0, -6.0], color=S.ACCENT3, lw=1.0)
    axa.text(-2.0, -6.0, T("provable", "可证"), fontsize=4.0 * cv.s,
             color="#4b5259", ha="left", va="center")
    axa.plot([6.0, 9.0], [-6.0, -6.0], color=S.ACCENT2, lw=1.0, ls=(0, (3, 1.5)))
    axa.text(9.4, -6.0, T("exceeds", "超限"), fontsize=4.0 * cv.s,
             color="#4b5259", ha="left", va="center")

    # ---- 上右：控制空间
    axb = cv.fig.add_axes([x0 + 0.196, 0.322, 0.140, 0.150])
    al = np.linspace(-8, 4, 44)
    yl_ = np.linspace(-3, 3, 34)
    AL, YL = np.meshgrid(al, yl_)
    face = 1.0 / (1.0 + np.exp(-(np.abs(YL) * 1.05 - AL * 0.42 - 1.1)))
    axb.contourf(AL, YL, face, levels=np.linspace(0, 1, 10), cmap="Greys",
                 alpha=0.26)
    ok = face < 0.5
    axb.plot(AL[ok], YL[ok], ".", ms=1.1, color=S.ACCENT3)
    axb.plot(AL[~ok], YL[~ok], "x", ms=0.95, color=S.ACCENT2, mew=0.45)
    axb.set_xlim(-8, 4)
    axb.set_ylim(-3, 3)
    axb.set_xlabel("$a_{\\rm long}$ (m/s$^2$)", fontsize=4.5 * cv.s, labelpad=0.8)
    axb.set_ylabel("$y_{\\rm lat}$ (m)", fontsize=4.5 * cv.s, labelpad=0.8)
    axb.tick_params(labelsize=3.7 * cv.s, length=1.2, width=0.5, pad=0.8)
    for sp in ("top", "right"):
        axb.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        axb.spines[sp].set_linewidth(0.5)

    cv.ax.text(x0 + 0.014, 0.306,
               T("$\\bullet\\ P_{\\rm hit}(u)\\leq\\varepsilon$   $\\times$ exceeds budget",
                 "$\\bullet\\ P_{\\rm hit}(u)\\leq\\varepsilon$   $\\times$ 超出预算"),
               fontsize=4.1 * cv.s, color="#4b5259", ha="left", va="top")

    # ---- 下：两个水平与阈值（真实单帧：rounD #531, t=2.48 s, ε_eff=0.076）
    axc = cv.fig.add_axes([x0 + 0.036, 0.055, 0.292, 0.135])
    axc.set_xlim(0, 1.28)
    axc.set_ylim(0, 2.05)
    axc.axis("off")
    thr = 1 - 0.0763
    bars = [(1.72, 0.440, "$A_c$", T("comfort $\\mathcal{U}_c$", "舒适 $\\mathcal{U}_c$"), "#8fa7bd"),
            (1.18, 0.932, "$A_e$", T("emergency $\\mathcal{U}_e$", "紧急 $\\mathcal{U}_e$"), "#7fa391")]
    for yy, val, sym, lab, col in bars:
        axc.add_patch(Rectangle((0.06, yy - 0.15), 0.78, 0.30, facecolor="none",
                                edgecolor="#c9ced5", lw=0.5))
        axc.add_patch(Rectangle((0.06, yy - 0.15), 0.78 * val, 0.30, facecolor=col,
                                edgecolor="none"))
        axc.text(0.045, yy, sym, fontsize=5.2 * cv.s, ha="right", va="center")
        axc.text(0.86, yy, lab, fontsize=4.3 * cv.s, ha="left", va="center",
                 color="#333a42")
        axc.text(0.085, yy, "%.2f" % val, fontsize=4.2 * cv.s, ha="left",
                 va="center", color="white")
    axc.axvline(0.06 + 0.78 * thr, color=S.ACCENT2, lw=0.85, ls=(0, (3, 2)))
    axc.text(0.06 + 0.78 * thr + 0.006, 2.00, "$1-\\varepsilon=0.924$",
             fontsize=4.6 * cv.s, color=S.ACCENT2, ha="left", va="top")
    axc.text(0.06, 0.66,
             T("$A_c<1-\\varepsilon\\leq A_e\\ \\Rightarrow$ danger",
               "$A_c<1-\\varepsilon\\leq A_e\\ \\Rightarrow$ 危险"),
             fontsize=4.4 * cv.s, ha="left", va="center", color="#333a42")
    axc.text(0.06, 0.34,
             T("$A_e<1-\\varepsilon\\ \\Rightarrow$ unavoidable",
               "$A_e<1-\\varepsilon\\ \\Rightarrow$ 不可规避"),
             fontsize=4.4 * cv.s, ha="left", va="center", color="#7a3b2a")
    axc.text(0.06, 0.03,
             T("rounD #531, $t=2.48$ s; $\\varepsilon_{\\rm eff}=0.076$",
               "rounD #531，$t=2.48$ s；$\\varepsilon_{\\rm eff}=0.076$"),
             fontsize=3.9 * cv.s, ha="left", va="bottom", color="#6b7280")


def panel_d(cv):
    """(A_c, A_e) 平面上的四级分区。"""
    x0, y0, x1, y1 = 0.688, 0.012, 0.988, 0.512
    cv.panel(x0, y0, x1, y1, "d",
             T("Four-level grading on the $(A_c,A_e)$ plane",
               "$(A_c,A_e)$ 平面上的四级分级"))
    ax = cv.fig.add_axes([x0 + 0.042, y0 + 0.098, 0.196, 0.300])
    thr = 1 - 0.05
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # 不可达：A_c > A_e（U_c ⊆ U_e）
    ax.add_patch(Polygon([[0, 0], [1, 0], [1, 1]], closed=True,
                         facecolor="#f2f3f5", edgecolor="none", zorder=1))
    # 发生：A_e < 1-ε，且 A_c ≤ A_e
    ax.add_patch(Polygon([[0, 0], [thr, thr], [0, thr]], closed=True,
                         facecolor="#f6dfd4", edgecolor="none", zorder=2))
    # 危险：A_c < 1-ε ≤ A_e
    ax.add_patch(Polygon([[0, thr], [thr, thr], [thr, 1], [0, 1]], closed=True,
                         facecolor="#f3e6c8", edgecolor="none", zorder=2))
    # 预警：A_c ≥ 1-ε
    ax.add_patch(Polygon([[thr, thr], [thr, 1], [1, 1]], closed=True,
                         facecolor="#dcece3", edgecolor="none", zorder=2))

    ax.plot([0, 1], [0, 1], color="#aab1b9", lw=0.55, zorder=3)
    ax.plot([0, thr], [thr, thr], color="#6d747c", lw=0.5, ls=(0, (3, 2)), zorder=3)
    ax.plot([thr, thr], [thr, 1], color="#6d747c", lw=0.5, ls=(0, (3, 2)), zorder=3)

    ax.text(0.33, 0.16, T("Unavoidable", "不可规避"), fontsize=5.2 * cv.s, ha="center",
            va="center", color="#7a3b2a", fontweight="bold", rotation=18)
    ax.text(0.42, 0.66, T("danger", "危险"), fontsize=5.2 * cv.s, ha="center",
            va="center", color="#8a6a1f", fontweight="bold")
    ax.text(0.80, 0.90, T("warning", "预警"), fontsize=5.2 * cv.s, ha="center",
            va="center", color="#2f5d4a", fontweight="bold")
    ax.text(0.74, 0.30, T("unreachable\n$\\mathcal{U}_c\\subseteq\\mathcal{U}_e$",
                          "不可达\n$\\mathcal{U}_c\\subseteq\\mathcal{U}_e$"),
            fontsize=3.9 * cv.s, ha="center", va="center", color="#6b7280")

    ax.set_xlabel("$A_c$", fontsize=4.9 * cv.s, labelpad=1.5)
    ax.set_ylabel("$A_e$", fontsize=4.9 * cv.s, labelpad=1.5)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(labelsize=3.7 * cv.s, length=1.2, width=0.5, pad=1.0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.5)
    ax.text(0.30, thr + 0.015, "$1-\\varepsilon$", fontsize=4.0 * cv.s, ha="center",
            va="bottom", color="#4b5259")
    cv.ax.text(x0 + 0.042, y0 + 0.038,
               T("safe if $P_{\\rm hit0}\\leq\\varepsilon$ (decided first)",
                 "若 $P_{\\rm hit0}\\leq\\varepsilon$ 则安全（先判）"),
               fontsize=3.9 * cv.s, ha="left", va="bottom", color="#6b7280")


def build(lang, scale, outdir, slide=False):
    S.apply(lang)
    i18n.set_lang(lang)
    # 幻灯片版：同样的四联版式，画布加宽、字号相对放大，放在 16:9 上仍可读。
    # 正文版按 8.6x6.9 排，幻灯片版按 10.8x6.9 排——同一份内容，两种观感。
    w, h = (10.8, 6.9) if slide else (BASE_W, BASE_H)
    fig = plt.figure(figsize=(w * scale, h * scale))
    cv = Canvas(fig)
    # 版面坐标不变，字号整体放大：同一张图既要能按 7.5 in 排进正文，也要能
    # 在幻灯片上按 11 in 显示。1.12 是在 8.6 in 画布上不产生叠字的实测上限。
    cv.s = scale * (1.50 if slide else 1.12)
    panel_a(cv)
    panel_b(cv)
    panel_c(cv)
    panel_d(cv)
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, "fig_framework_slide_%s" % lang if slide
                        else "fig_framework_v2_%s" % lang)
    fig.savefig(base + ".png", dpi=420)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print("→", base)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="both", choices=("en", "zh", "both"))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--outdir", default=os.path.join(ROOT, "runs", "figs"))
    ap.add_argument("--slide", action="store_true", help="幻灯片版：加宽画布、放大字号")
    a = ap.parse_args()
    langs = ["en", "zh"] if a.lang == "both" else [a.lang]
    for lang in langs:
        build(lang, a.scale, a.outdir, slide=a.slide)
    return 0


if __name__ == "__main__":
    sys.exit(main())
