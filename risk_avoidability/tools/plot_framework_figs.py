#!/usr/bin/env python
"""总体框架图（对标 GA2AD Fig.1）。

版式取向与 GA2AD Fig.1 一致：四个分区 a/b/c/d，**a 给架构、b/c/d 各展开一个
关键机制并且都带真实图形**（而不是只用文字框填满）。刻意避开"大圆角色块 +
渐变 + 图标"的幻灯片画法：细线、浅底色、直角折线、小号无衬线字，灰度打印
也能区分。

原理解释图在 `plot_principle_figs.py`。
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

from experiments.viz import style as S, diagram as D, i18n  # noqa: E402
from experiments.viz.i18n import T  # noqa: E402


def save(fig, outdir, name, fmts=("png", "pdf")):
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, name + i18n.suffix())
    for f in fmts:
        fig.savefig("%s.%s" % (base, f), dpi=330 if f == "png" else None)
    plt.close(fig)
    print("→", base)
    return base


def panel2(ax, x0, y0, x1, y1, tag="", title="", kind="plain", fontsize=8.4,
           tag_fontsize=12.5, zorder=2, fill_alpha=0.10, title_gap=0.013):
    """`D.panel` 的本地变体：底色与边框分开给透明度。

    `D.panel` 把 alpha 同时套在填色和边框上，四个分区整格的浅色底在打印
    预览里仍然读成"四张彩色卡片"。这里把底色压到接近留白（用于弱提示、
    灰度仍可分辨），但保留一条不透明的细边框——边框才是分区应该依赖的
    视觉线索，不是色块。不改 `experiments/viz/diagram.py`，因为那个模块
    被其他原理图共用，这里只影响框架图自己。
    """
    fc, ec = D.TINT.get(kind, D.TINT["plain"])
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                            facecolor=fc, edgecolor="none", alpha=fill_alpha,
                            zorder=zorder))
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                            facecolor="none", edgecolor=ec, linewidth=1.0,
                            zorder=zorder + 1))
    ty = y1 - 0.016
    if tag:
        ax.text(x0 + 0.009, ty, tag, fontsize=tag_fontsize, fontweight="bold",
                color=S.INK, va="center", ha="left", zorder=zorder + 2)
    if title:
        ax.text(x0 + 0.009 + (0.016 if tag else 0.0), ty, title,
                fontsize=fontsize, fontweight="bold", color=S.INK,
                va="center", ha="left", zorder=zorder + 2, linespacing=1.3)
    return (x0 + 0.010, y0 + 0.010, x1 - 0.010, ty - title_gap)


# ================================================================== 框架总图

def fig_framework(outdir):
    fig = plt.figure(figsize=(14.2, 10.0))
    ax = D.blank_axes(fig.add_axes([0, 0, 1, 1]))

    # ---------------------------------------------------------- 分区版面
    # 分区底色压到接近留白：整格大色块是"幻灯片卡片"的主要来源，学术图里
    # 分区应该几乎靠细边框 + 角标区分，颜色只用来做极轻的提示（印刷/灰度下
    # 仍可分辨），不应在视觉上与小方框的功能色（b01..b06）抢注意力。边框保持
    # 不透明，承担分区线索（见 panel2）。
    PA = panel2(ax, 0.014, 0.468, 0.652, 0.972, "a",
                T("Closed-loop pipeline for spatio-temporal risk\n"
                  "representation and avoidance decision-making",
                  "碰撞风险时空表征与避撞决策的闭环流程"),
                kind="plain", fontsize=8.6, fill_alpha=0.10)
    panel2(ax, 0.664, 0.468, 0.986, 0.972, "b",
           T("Temporal knowledge graph:\nevidence-driven tightening of "
             "$\\varepsilon$",
             "时序知识图谱：由证据驱动的 $\\varepsilon$ 收紧"),
           kind="kg", fontsize=8.6, fill_alpha=0.10)
    panel2(ax, 0.014, 0.022, 0.652, 0.452, "c",
           T("Avoidability solving: from the action set to the two "
             "attainable safety levels",
             "可规避性求解：从动作集到两个可达安全水平"),
           kind="solve", fontsize=8.6, fill_alpha=0.08)
    panel2(ax, 0.664, 0.022, 0.986, 0.452, "d",
           T("Four-level grading in the $(A_c, A_e)$ plane",
             "$(A_c, A_e)$ 平面上的四级分级"),
           kind="repr", fontsize=8.6, fill_alpha=0.08)

    # ======================================================= (a) 六阶段闭环
    col = [0.128, 0.334, 0.540]
    row = [0.868, 0.745, 0.622]
    yout = 0.576
    BW, BH = 0.166, 0.080

    b01 = D.box(ax, col[0], row[0], BW, BH,
                T("\u2460 Multi-source scene input\n"
                  "LevelX tracks · lanelet map\n"
                  "ego state · visibility set",
                  "\u2460 多源场景输入\n"
                  "LevelX 轨迹 · lanelet 地图\n"
                  "主车状态 · 可见性集合"),
                kind="input", fontsize=6.7)
    b02 = D.box(ax, col[1], row[0], BW, BH,
                T("\u2461 Multi-modal prediction (QTP)\n"
                  "dilated TCN + cross-attention\n"
                  "quantile head · ghost agents",
                  "\u2461 多模态轨迹预测（QTP）\n"
                  "膨胀 TCN + 交叉注意力\n"
                  "分位数头 · 遮挡幽灵体"),
                kind="predict", fontsize=6.7)
    b03 = D.box(ax, col[2], row[0], BW, BH,
                T("\u2462 Conformal prediction region\n"
                  "split-conformal on residuals\n"
                  "coverage $\\geq 1-\\alpha$",
                  "\u2462 共形预测区域\n"
                  "残差上的分裂共形校准\n"
                  "覆盖率 $\\geq 1-\\alpha$"),
                kind="predict", fontsize=6.7)
    b04 = D.box(ax, col[2], row[1], BW, BH,
                T("④ Avoidability solving\n"
                  "$A_c, A_e$ from $\\mathcal{U}_c \\subseteq "
                  "\\mathcal{U}_e$ at fixed $u$\n"
                  "chance constraint $P_{\\mathrm{hit}}(u) \\leq \\varepsilon$",
                  "④ 可规避性求解\n"
                  "固定动作 $u$，由 $\\mathcal{U}_c \\subseteq "
                  "\\mathcal{U}_e$ 得 $A_c, A_e$\n"
                  "机会约束 $P_{\\mathrm{hit}}(u) \\leq \\varepsilon$"),
                kind="solve", fontsize=6.7)
    b05 = D.box(ax, col[1], row[1], BW, BH,
                T("\u2464 Spatio-temporal risk\n"
                  "representation\n"
                  "avoidable field · WCS · TAI · LRP",
                  "\u2464 风险的时空表征\n"
                  "可规避性场 · 最坏切片\n"
                  "时间可规避指数 · 最晚响应点"),
                kind="repr", fontsize=6.7)
    b06 = D.box(ax, col[0], row[1], BW, BH,
                T("\u2465 Decision and executable\n"
                  "verification\n"
                  "multi-modal MPC · ASM · E-LRP",
                  "\u2465 决策与可执行性验证\n"
                  "多模态闭环 MPC · 动作切换\n"
                  "可执行最晚响应点校验"),
                kind="decide", fontsize=6.7)
    bout = D.box(ax, col[0], yout, BW, 0.072,
                 T("Model output\n"
                   "phase warning · LRP quantile\n"
                   "control command $(a, \\delta)$",
                   "模型输出\n"
                   "相态预警 · 最晚响应点分位数\n"
                   "控制量 $(a, \\delta)$"),
                 kind="plain", fontsize=6.7)

    D.arrow(ax, b01, b02, "r", "l", lw=1.0)
    D.arrow(ax, b02, b03, "r", "l", lw=1.0)
    D.arrow(ax, b03, b04, "b", "t", lw=1.0)
    D.arrow(ax, b04, b05, "l", "r", lw=1.0)
    D.arrow(ax, b05, b06, "l", "r", lw=1.0)
    D.arrow(ax, b06, bout, "b", "t", lw=1.0)

    # 中间量标注一律放在**行间空档**里（不是贴着箭头），因此永远压不到框上。
    band_top = 0.5 * (row[0] + BH / 2 + (PA[3] - 0.004))
    band_mid = 0.5 * (row[0] - BH / 2 + row[1] + BH / 2)
    band_low = 0.5 * (row[1] - BH / 2 + yout + 0.036)
    D.flow_label(ax, 0.5 * (col[0] + col[1]), band_top,
                 T("history + interaction graph", "历史轨迹 + 交互图"))
    D.flow_label(ax, 0.5 * (col[1] + col[2]), band_top,
                 "$\\{(\\mu_k,\\Sigma_k,\\pi_k)\\}_{k=1}^{K}$")
    D.flow_label(ax, 0.5 * (col[1] + col[2]), band_mid,
                 "$a_c,\\ a_e,\\ P_{\\mathrm{hit}}$")
    D.flow_label(ax, 0.5 * (col[0] + col[1]), band_mid,
                 T("avoidability field", "可规避性场"))
    D.flow_label(ax, col[2] + 0.052, 0.5 * (row[0] + row[1]),
                 T("calibrated $\\Sigma'_k$", "校准后 $\\Sigma'_k$"))
    D.flow_label(ax, col[0] + 0.058, band_low,
                 T("verified command", "通过校验的控制量"))

    # 状态回写闭环：走分区框左侧的垂直通道
    xl = 0.040
    ax.plot([col[0] - BW / 2, xl], [yout, yout], color=S.ACCENT2, lw=1.0,
            ls=(0, (5, 3)), zorder=7)
    ax.plot([xl, xl], [yout, row[0]], color=S.ACCENT2, lw=1.0, ls=(0, (5, 3)),
            zorder=7)
    D.arrow(ax, (xl, row[0]), (col[0] - BW / 2, row[0]), lw=1.0,
            color=S.ACCENT2, ls=(0, (5, 3)))
    ax.text(xl - 0.011, 0.5 * (row[0] + yout),
            T("state feedback $\\to$ next cycle",
              "状态回写 $\\to$ 下一周期"),
            fontsize=6.2, color=S.ACCENT2, rotation=90, ha="center",
            va="center")

    D.legend_chips(ax, [
        (T("Scene input", "场景输入"), D.TINT["input"][0]),
        (T("Prediction + calibration", "预测与校准"), D.TINT["predict"][0]),
        (T("Avoidability solving", "可规避性求解"), D.TINT["solve"][0]),
        (T("Risk representation", "风险表征"), D.TINT["repr"][0]),
        (T("Decision + verification", "决策与验证"), D.TINT["decide"][0]),
    ], x=0.030, y=0.476, dx=0.122, fontsize=6.2)

    # ============================================= (b) 知识图谱的两条通道
    _panel_b_kg(fig, ax, row, col, BW)

    # ============================ (c) 可规避性求解的三步展开（工作空间→控制空间）
    _panel_c(fig, ax)

    # ============================ (d) (a_c, a_e) 平面上的四级分级
    _panel_d(fig, ax)

    return save(fig, outdir, "fig_framework")




def _panel_b_kg(fig, ax, row, col, BW):
    """b：知识图谱的两条通道。

    通道①（预算）：快照差分得到四族事件，事件强度收紧 ε_eff，回灌求解器。
    通道②（边界）：边不再只带"距离近"，而带方向、车道带与可达性；对横向
    重叠的边算随动坐标系面间距，与 d_LRP = v·t_d + v²/(2a) 比较，越界即在
    相态判定中否决 safe。两条通道都只增加保守性，不放松原有约束。
    """
    # ---- 快照链
    snap_x = [0.706, 0.771, 0.836, 0.901]
    sy = 0.884
    rng = np.random.default_rng(7)
    base_pos = np.array([[0.0, 0.024], [-0.016, -0.002], [0.016, -0.004],
                         [0.0, -0.027]])
    ev_tags = [T("edge birth", "边新生"), T("type flip", "类型翻转"),
               T("risk escalation", "风险升级")]
    for i, sx in enumerate(snap_x):
        ax.add_patch(Rectangle((sx - 0.025, sy - 0.038), 0.050, 0.076,
                               facecolor="white", edgecolor=S.GRID,
                               linewidth=0.7, zorder=5))
        pos = base_pos + rng.normal(0, 0.0016, base_pos.shape)
        for p_ in range(len(pos)):
            for q_ in range(p_ + 1, len(pos)):
                if (p_ + q_ + i) % 3 == 0:
                    continue
                hot = (i >= 2 and p_ == 0 and q_ == 2)
                ax.plot([sx + pos[p_, 0], sx + pos[q_, 0]],
                        [sy + pos[p_, 1], sy + pos[q_, 1]],
                        color=S.ACCENT2 if hot else "#b4a87c",
                        lw=1.1 if hot else 0.55, zorder=6)
        for j, p_ in enumerate(pos):
            ax.add_patch(Circle((sx + p_[0], sy + p_[1]), 0.0055,
                                facecolor=S.EGO_COLOR if j == 0 else "#cfd6de",
                                edgecolor=S.INK, linewidth=0.45, zorder=7))
        ax.text(sx, sy - 0.046, "$T_%d$" % (i + 1), ha="center", va="top",
                fontsize=6.4, color=S.INK)
        if i < 3:
            xm = 0.5 * (sx + snap_x[i + 1])
            D.arrow(ax, (sx + 0.026, sy), (snap_x[i + 1] - 0.026, sy),
                    lw=0.75, color="#8d8469")
            ax.text(xm, sy + 0.044, ev_tags[i], ha="center", va="bottom",
                    fontsize=5.3, color="#6f6850")
    ax.text(0.836, 0.828,
            T("snapshot differencing $\\to$ typed risk events",
              "快照差分 $\\to$ 带类型的风险事件"),
            ha="center", va="top", fontsize=6.3, color=S.INK)

    # ---- 边的语义属性（本轮的改动）
    ax.add_patch(Rectangle((0.672, 0.694), 0.308, 0.112, facecolor="#fbfaf6",
                           edgecolor=S.GRID, linewidth=0.7, zorder=0.5))
    ax.text(0.680, 0.793,
            T("edge attributes replace distance alone:",
              "边属性取代\"只用距离\"："),
            fontsize=5.9, color=S.MUTED, va="center")
    ax.text(0.680, 0.762,
            T("direction $\\cdot$ lane band $\\cdot$ reachability",
              "方向 $\\cdot$ 车道带 $\\cdot$ 可达性"),
            fontsize=6.3, color=S.INK, va="center", fontweight="bold")
    rows = [
        (T("$e \\!-\\! n_1$  same lane $\\cdot$ following $\\cdot$ same heading"
           " $\\cdot$ gap 6.2 m", 
           "$e \\!-\\! n_1$  同车道 $\\cdot$ 跟随 $\\cdot$ 同向 $\\cdot$ 面间距 6.2 m"),
         S.ACCENT2,
         T("$\\Rightarrow$ reachable, enters the boundary",
           "$\\Rightarrow$ 可达，参与边界"),
         T("reachable", "可达")),
        (T("$e \\!-\\! n_2$  adjacent lane $\\cdot$ side-by-side $\\cdot$ "
           "no lateral overlap",
           "$e \\!-\\! n_2$  邻道 $\\cdot$ 并排 $\\cdot$ 横向不重叠"),
         S.MUTED,
         T("$\\Rightarrow$ gap $=\\infty$, not a boundary threat",
           "$\\Rightarrow$ 面间距 $=\\infty$，不构成越界"),
         T("unreachable", "不可达")),
    ]
    for k, (txt, cc, tail, _tag) in enumerate(rows):
        yy = 0.736 - k * 0.030
        ax.text(0.680, yy, txt, fontsize=5.5, color=S.INK, va="center")
        ax.text(0.680, yy - 0.014, tail, fontsize=5.3, color=cc, va="center")

    # ---- 通道① 预算：ε 跟随证据强度
    ax.text(0.680, 0.664, T("\u2460 events $\\to$ risk budget",
                            "通道\u2460：事件 $\\to$ 风险预算"),
            fontsize=6.1, color=S.INK, va="center", fontweight="bold")
    axe = fig.add_axes([0.694, 0.556, 0.126, 0.092])
    t = np.linspace(0, 10, 300)
    ev = (0.18 + 0.68 * np.exp(-((t - 3.2) / 1.05) ** 2)
          + 0.86 * np.exp(-((t - 7.0) / 0.80) ** 2))
    ev = np.clip(ev, 0, 1.25) / 1.25
    eps0 = 0.05
    eps = eps0 * (1 - 0.74 * ev)
    ratchet = eps0 * (1 - 0.74 * np.maximum.accumulate(ev))
    axe.fill_between(t, 0, ev * eps0, color="#c2b48a", alpha=0.26, zorder=2)
    axe.plot(t, ratchet, color=S.MUTED, lw=0.9, ls=(0, (4, 3)), zorder=4)
    axe.plot(t, eps, color=S.ACCENT2, lw=1.4, zorder=5)
    axe.axhline(eps0, color=S.INK, lw=0.6, ls=":", zorder=3)
    axe.set_xlim(0, 10)
    axe.set_ylim(0, 0.060)
    axe.set_xticks([])
    axe.set_yticks([])
    for sp in axe.spines.values():
        sp.set_color(S.GRID)
    axe.text(9.7, eps0 + 0.0022, "$\\varepsilon_0$", fontsize=5.4, color=S.INK,
             ha="right", va="bottom")
    axe.text(-0.02, 0.5, "$\\varepsilon_{\\mathrm{eff}}$", transform=axe.transAxes,
             fontsize=5.8, color=S.ACCENT2, ha="right", va="center", rotation=90)
    ax.text(0.828, 0.590,
            T("evidence up $\\Rightarrow$ tighter;\n"
              "evidence decay $\\Rightarrow$ relaxes back",
              "证据增强 $\\Rightarrow$ 收紧；\n证据消退 $\\Rightarrow$ 回放"),
            fontsize=4.9, color=S.MUTED, va="center", ha="left", linespacing=1.3)

    # ---- 通道② 边界：车道感知面间距 vs 制动距离
    ax.text(0.680, 0.522, T("\u2461 semantic edges $\\to$ braking boundary",
                            "通道\u2461：语义边 $\\to$ 制动边界"),
            fontsize=6.1, color=S.INK, va="center", fontweight="bold")
    axg = fig.add_axes([0.694, 0.486, 0.126, 0.030])
    tt = np.linspace(0, 3, 120)
    gap = 9.0 - 2.9 * tt
    dlrp = 0.4 + 0.55 * tt + 1.15 * np.clip(tt - 1.0, 0, None) ** 2 * 0.35
    axg.plot(tt, gap, color=S.ACCENT, lw=1.2)
    axg.plot(tt, dlrp, color=S.ACCENT2, lw=1.2, ls=(0, (3, 2)))
    cross = np.argmax(gap <= dlrp)
    if gap[cross] <= dlrp[cross]:
        axg.axvspan(tt[cross], 3.0, color=S.PHASE_COLORS["danger"], alpha=0.22,
                    lw=0, zorder=1)
        axg.annotate(T("crossed", "越界"), xy=(tt[cross], gap[cross]),
                     xytext=(tt[cross] + 0.35, gap[cross] + 2.4),
                     fontsize=5.0, color=S.PHASE_COLORS["danger"],
                     arrowprops=dict(arrowstyle="-", color=S.PHASE_COLORS["danger"],
                                     lw=0.5))
    axg.set_xlim(0, 3)
    axg.set_ylim(0, 10)
    axg.set_xticks([])
    axg.set_yticks([])
    for sp in axg.spines.values():
        sp.set_color(S.GRID)
    ax.text(0.828, 0.508,
            T("solid: lane-aware gap\ndashed: $d_{\\mathrm{LRP}}(v)$",
              "实线：车道感知面间距\n虚线：$d_{\\mathrm{LRP}}(v)$"),
            fontsize=4.9, color=S.MUTED, va="center", ha="left", linespacing=1.3)

    ax.text(0.680, 0.478,
            T("both channels only add conservatism: \u2460 tightens "
              "$\\varepsilon_{\\mathrm{eff}}$, \u2461 vetoes \"safe\"",
              "两条通道只增加保守性：\u2460 收紧 "
              "$\\varepsilon_{\\mathrm{eff}}$，\u2461 否决\"安全\""),
            fontsize=5.6, color=S.MUTED, va="center")

    # 两条通道回灌 ④
    xk, ykr = 0.678, 0.500
    ax.plot([xk, xk], [ykr, row[1]], color="#8d8469", lw=0.9,
            ls=(0, (4, 3)), zorder=7)
    D.arrow(ax, (xk, row[1]), (col[2] + BW / 2, row[1]), lw=0.9,
            color="#8d8469", ls=(0, (4, 3)))



def _panel_c(fig, ax):
    """c：固定动作 u → 跨假设评估 P_hit(u) → 两重可证集。三格横向流程。"""
    eps = 0.12

    # ---- c1：工作空间里的动作扇面
    # 路面是"宽而扁"的对象：坐标区必须按等比配一个扁盒子，否则 equal aspect
    # 会把 y 轴撑开（datalim）或把图挤成一条缝（box）。
    ax1 = fig.add_axes([0.028, 0.178, 0.205, 0.137])
    D.blank_axes(ax1, (-4, 28), (-7.5, 7.5))
    D.straight_road(ax1, (-4, 0), (28, 0), 11.0, lanes=3)
    D.vehicle(ax1, 0, -3.6, 0, fc=S.EGO_COLOR, ec=S.EGO_EDGE)
    # 目标车放在 ego **同车道正前方**：经典追尾冲突。这样"减速到停"与"换道绕开"
    # 都讲得通，而"保持车速"必然撞上 —— 动作的可证/不可证有了一致的物理解释。
    D.vehicle(ax1, 18, -3.6, 0, fc=S.OTHER_COLOR, ec=S.OTHER_EDGE)

    # 目标车两条预测模态 + 共形椭圆链（不确定性随时域增长）
    for dy_end, c in ((-3.6, S.SERIES[0]), (0.0, S.SERIES[2])):
        xs = np.linspace(18, 26, 26)
        ys = -3.6 + (dy_end + 3.6) * np.linspace(0, 1, 26) ** 1.8
        ax1.plot(xs, ys, color=c, lw=1.0, ls=(0, (4, 2)), zorder=7)
        D.cov_chain(ax1, np.c_[xs, ys], np.linspace(0.5, 2.6, 26), color=c,
                    alpha=0.12, lw=0.0, every=5, zorder=6)

    # ego 的候选动作预演。注意：弧长必须是**单调不减**的（停住就不再后退），
    # 用 maximum.accumulate；之前误用 minimum.accumulate，把整条路径压成了 0。
    # p_hit 与几何自洽：停在目标之前 / 横向让开 → 可证；贴近或保持车速 → 不可证。
    acts = [(-6.4, 0.0, 0.02, "ue"), (-4.2, 0.0, 0.05, "ue"),
            (-1.2, 3.4, 0.06, "uc"), (-2.4, 0.0, 0.46, "uc"),
            (0.0, 0.0, 0.62, "uc"), (-1.0, 1.8, 0.31, "uc")]
    tips = {"ok": [], "bad": []}
    tt = np.linspace(0, 3.0, 60)
    v0 = 8.0
    for a_long, y_lat, p_hit, st in acts:
        tb = np.clip(tt - 0.7, 0, None)
        t_stop = max(0.0, -v0 / a_long) if a_long < 0 else 1e9
        tb = np.minimum(tb, t_stop)
        s = np.maximum.accumulate(v0 * np.minimum(tt, 0.7 + t_stop)
                                  + 0.5 * a_long * tb ** 2)
        lat = -3.6 + y_lat * np.clip((tt - 0.7) / 1.2, 0, 1) ** 2
        ok = p_hit <= eps
        c = S.PHASE_COLORS["safe"] if ok else S.PHASE_COLORS["danger"]
        ax1.plot(s, lat, color=c, lw=1.2, zorder=9,
                 ls="-" if st == "uc" else (0, (3, 2)), alpha=0.95)
        ax1.plot([s[-1]], [lat[-1]], marker="o", ms=3.0, mfc=c, mec="white",
                 mew=0.6, zorder=11)
        tips["ok" if ok else "bad"].append((s[-1], lat[-1]))
    # 把端点连同 ego 起点围成扇面并填充 —— 折线只画出"前沿"，填充才画出"集合"
    for key, c, al in (("bad", S.PHASE_COLORS["danger"], 0.13),
                       ("ok", S.PHASE_COLORS["safe"], 0.20)):
        pts = sorted(tips[key], key=lambda p: math.atan2(p[1] + 3.6, p[0]))
        if len(pts) >= 2:
            ax1.add_patch(Polygon([(0.0, -3.6)] + pts, closed=True,
                                  facecolor=c, alpha=al, edgecolor="none",
                                  zorder=8))
            ax1.plot(*zip(*pts), color=c, lw=1.5, alpha=0.9, zorder=10,
                     solid_capstyle="round")
    ax1.annotate(T("certifiable reachable front",
                   "可证可达前沿"),
                 xy=(np.mean([p[0] for p in tips["ok"]]),
                     np.mean([p[1] for p in tips["ok"]])),
                 xytext=(0.74, 1.17), textcoords="axes fraction",
                 ha="center", va="center", fontsize=6.0, color="#1f4f43",
                 zorder=13, annotation_clip=False,
                 arrowprops=dict(arrowstyle="-|>", color="#1f4f43", lw=0.8,
                                 shrinkB=3.0))
    ax1.legend(handles=[
        plt.Line2D([], [], color=S.PHASE_COLORS["safe"], lw=1.2,
                   label="$P_{\\mathrm{hit}}(u) \\leq \\varepsilon$"),
        plt.Line2D([], [], color=S.PHASE_COLORS["danger"], lw=1.2,
                   label="$P_{\\mathrm{hit}}(u) > \\varepsilon$"),
        plt.Line2D([], [], color=S.MUTED, lw=1.2, ls="-",
                   label=T("$u \\in \\mathcal{U}_c$ (comfort)",
                           "$u \\in \\mathcal{U}_c$（舒适）")),
        plt.Line2D([], [], color=S.MUTED, lw=1.2, ls=(0, (3, 2)),
                   label=T("$u \\in \\mathcal{U}_e$ (emergency)",
                           "$u \\in \\mathcal{U}_e$（紧急）")),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=5.8,
        handlelength=1.6, borderpad=0.3, labelspacing=0.26,
        columnspacing=1.0, framealpha=0.0)
    ax1.text(0.5, 1.40,
             T("(c1) action fan in the workspace",
               "(c1) 工作空间中的动作扇面"),
             transform=ax1.transAxes, ha="center", va="bottom", fontsize=7.0,
             color=S.INK, fontweight="bold")

    # ---- c2：控制空间 (a_long, y_lat)
    ax2 = fig.add_axes([0.272, 0.095, 0.148, 0.218])
    ax2.set_xlim(-8.4, 0.6)
    ax2.set_ylim(-3.9, 3.9)
    ax2.add_patch(Rectangle((-7.75, -3.5), 7.75, 7.0, facecolor="#f6f7f9",
                            edgecolor=S.GRID, linewidth=0.9, zorder=2))
    ax2.add_patch(Rectangle((-7.75, -3.5), 7.75, 7.0, facecolor="none",
                            edgecolor=S.PHASE_COLORS["safe"], linewidth=1.2,
                            ls=(0, (4, 2)), zorder=4))
    ax2.add_patch(Rectangle((-3.2, -1.6), 3.2, 3.2,
                            facecolor=S.ACCENT, alpha=0.14, edgecolor=S.ACCENT,
                            linewidth=1.2, zorder=3))
    rng = np.random.default_rng(11)
    for a_long in np.linspace(-7.3, -0.3, 7):
        for y_lat in np.linspace(-3.1, 3.1, 7):
            p = 1.0 / (1.0 + math.exp(2.1 * (-a_long - 2.3 - 0.45 * abs(y_lat))))
            p *= (1.0 + 0.12 * rng.normal())
            ok = p <= eps + 0.16
            inner = (-3.2 <= a_long <= 0.0) and (abs(y_lat) <= 1.6)
            ax2.scatter([a_long], [y_lat], s=15 if ok else 11,
                        marker="o" if inner else "s",
                        facecolor=(S.PHASE_COLORS["safe"] if ok
                                   else S.PHASE_COLORS["danger"]),
                        edgecolor="white", linewidth=0.4, zorder=8)
    ax2.text(-1.6, 0.0, "$\\mathcal{U}_c$", fontsize=9.0, color="#13334f",
             ha="center", va="center", zorder=9,
             path_effects=S.halo(2.0, "white"))
    ax2.text(-7.75, 3.68, "$\\mathcal{U}_e$", fontsize=9.0, color="#1f4f43",
             ha="left", va="center", zorder=9)
    ax2.set_xlabel(T("longitudinal $a_{\\mathrm{long}}$ (m/s$^2$)",
                     "纵向 $a_{\\mathrm{long}}$ (m/s$^2$)"), fontsize=6.6,
                   labelpad=1.6)
    ax2.set_ylabel(T("lateral clearance $y_{\\mathrm{lat}}$ (m)",
                     "横向净空 $y_{\\mathrm{lat}}$ (m)"), fontsize=6.6,
                   labelpad=1.6)
    ax2.tick_params(labelsize=6.0, length=2.4, pad=1.4)
    S.tidy(ax2, grid_axis="")
    ax2.text(0.5, 1.015,
             T("(c2) certifiable actions in $\\mathcal{U}$",
               "(c2) 控制集 $\\mathcal{U}$ 中的可证动作"),
             transform=ax2.transAxes, ha="center", va="bottom", fontsize=7.0,
             color=S.INK, fontweight="bold")

    # ---- c3：两个测度相对 1−ε 的位置 → 相态
    ax3 = fig.add_axes([0.458, 0.095, 0.180, 0.218])
    D.blank_axes(ax3, (0, 1), (0, 1))
    for i, (lab, val, c, y) in enumerate((
            ("$A_c$", 0.42, S.ACCENT, 0.74),
            ("$A_e$", 0.93, S.PHASE_COLORS["safe"], 0.54))):
        ax3.add_patch(Rectangle((0.14, y - 0.055), 0.78, 0.110,
                                facecolor="#f2f4f6", edgecolor=S.GRID,
                                linewidth=0.7, zorder=3))
        ax3.add_patch(Rectangle((0.14, y - 0.055), 0.78 * val, 0.110,
                                facecolor=c, alpha=0.52, edgecolor=c,
                                linewidth=0.9, zorder=4))
        ax3.text(0.115, y, lab, ha="right", va="center", fontsize=8.6,
                 color=S.INK)
        # 数值写在填充条**内部**右端，避免长条时撞上 1−ε 判据虚线
        ax3.text(0.14 + 0.78 * val - 0.014, y, "%.2f" % val, ha="right",
                 va="center", fontsize=6.6, color="white", zorder=8,
                 fontweight="bold")
    xt = 0.14 + 0.78 * (1 - eps)
    ax3.plot([xt, xt], [0.44, 0.86], color=S.ACCENT2, lw=1.3,
             ls=(0, (4, 2)), zorder=7)
    ax3.text(xt, 0.875, "$1-\\varepsilon$", ha="center", va="bottom",
             fontsize=7.4, color=S.ACCENT2)
    ax3.add_patch(Rectangle((0.14, 0.255), 0.78, 0.050,
                            facecolor=S.PHASE_COLORS["danger"],
                            edgecolor="none", zorder=5))
    ax3.text(0.53, 0.225,
             T("$A_c < 1-\\varepsilon \\leq A_e$  $\\Rightarrow$  Danger",
               "$A_c < 1-\\varepsilon \\leq A_e$  $\\Rightarrow$  危险"),
             ha="center", va="top", fontsize=7.0, color=S.INK,
             fontweight="bold")
    ax3.text(0.53, 0.135,
             T("no comfortable manoeuvre attains the\n"
               "constraint; an emergency one still does",
               "没有舒适动作能达到约束，\n但紧急动作仍可达到"),
             ha="center", va="top", fontsize=6.3, color=S.MUTED,
             linespacing=1.32)
    ax3.text(0.5, 1.015,
             T("(c3) levels vs. the $1-\\varepsilon$ criterion",
               "(c3) 两个水平与 $1-\\varepsilon$ 判据"),
             transform=ax3.transAxes, ha="center", va="bottom", fontsize=7.0,
             color=S.INK, fontweight="bold")

    for x0, x1 in ((0.234, 0.266), (0.424, 0.452)):
        D.arrow(ax, (x0, 0.204), (x1, 0.204), lw=1.1, color=S.INK)


def _panel_d(fig, ax):
    """d：四级分级在 (a_c, a_e) 平面上的划分。只有 a_c ≤ a_e 的半平面有定义。"""
    axd = fig.add_axes([0.722, 0.088, 0.228, 0.268])
    eps = 0.12
    thr = 1 - eps
    axd.set_xlim(0, 1)
    axd.set_ylim(0, 1)
    axd.set_aspect("equal")

    # 无定义区：a_e < a_c 与 A_c ⊆ A_e 矛盾
    axd.add_patch(Polygon([(0, 0), (1, 0), (1, 1)], closed=True,
                          facecolor="#eceef1", edgecolor="none", zorder=2))
    axd.text(0.74, 0.22, T("not realisable\n($\\mathcal{U}_c \\subseteq "
                           "\\mathcal{U}_e \\Rightarrow A_c \\leq A_e$)",
                           "不可能取到\n（$\\mathcal{U}_c \\subseteq "
                           "\\mathcal{U}_e \\Rightarrow A_c \\leq A_e$）"),
             ha="center", va="center", fontsize=6.0, color="#9aa2ac",
             linespacing=1.3, zorder=3)
    axd.plot([0, 1], [0, 1], color="#b9bec6", lw=0.8, zorder=4)

    # 口径见 docs/action_conditioned_solver.md §4：
    #   warning: A_c ≥ 1−ε  /  danger: A_c < 1−ε ≤ A_e  /  occurrence: A_e < 1−ε
    # 三块区都只在可实现半平面 A_e ≥ A_c（对角线**上方**）内。
    # safe 不是该平面上的区域 —— 它由 p_hit0 ≤ ε 判定，落在 warning 区之内。
    axd.add_patch(Polygon([(thr, thr), (1, 1), (thr, 1)], closed=True,
                          facecolor=S.PHASE_COLORS["warning"], alpha=0.42,
                          edgecolor="none", zorder=5))
    axd.add_patch(Polygon([(0, thr), (thr, thr), (thr, 1), (0, 1)],
                          closed=True, facecolor=S.PHASE_COLORS["danger"],
                          alpha=0.42, edgecolor="none", zorder=5))
    axd.add_patch(Polygon([(0, 0), (thr, thr), (0, thr)], closed=True,
                          facecolor=S.PHASE_COLORS["occurrence"], alpha=0.42,
                          edgecolor="none", zorder=5))
    # safe 嵌在 warning 区内，用斜线填充区分：同一个 (A_c, A_e) 点，
    # 再看 p_hit0 是否 ≤ ε 才能分出 safe 与 warning。
    axd.add_patch(Polygon([(thr, thr), (1, 1), (thr, 1)], closed=True,
                          facecolor="none", hatch="////", alpha=0.95,
                          edgecolor=S.PHASE_COLORS["safe"], linewidth=0.0,
                          zorder=6))

    axd.axvline(thr, color=S.ACCENT2, lw=1.1, ls=(0, (4, 2)), zorder=7)
    axd.axhline(thr, color=S.ACCENT2, lw=1.1, ls=(0, (4, 2)), zorder=7)
    axd.text(thr - 0.015, 0.985, "$1-\\varepsilon$", ha="right", va="top",
             fontsize=7.0, color=S.ACCENT2)
    axd.text(1.012, thr, "$1-\\varepsilon$", ha="left", va="center",
             fontsize=7.0, color=S.ACCENT2, rotation=90)

    lab = [(0.44, 0.940, i18n.phase("danger"), "#7d1c1f"),
           (0.265, 0.585, i18n.phase("occurrence"), "#8a3f16")]
    for x, y, txt, c in lab:
        axd.text(x, y, txt, ha="center", va="center", fontsize=7.6,
                 color=c, fontweight="bold", zorder=9,
                 path_effects=S.halo(1.8, "white"))
    # warning 区是一条很窄的三角，标签放到坐标区**外**再用引线指回去
    axd.annotate("%s / %s" % (i18n.phase("warning"), i18n.phase("safe")),
                 xy=(0.962, 0.982), xytext=(0.52, 1.145), fontsize=7.4,
                 color="#7a5a12", fontweight="bold", zorder=10, ha="center",
                 va="center", annotation_clip=False,
                 arrowprops=dict(arrowstyle="-|>", color="#7a5a12", lw=0.9,
                                 shrinkB=2.0))
    axd.text(0.52, 1.072,
             T("$p^{0}_{\\mathrm{hit}} \\leq \\varepsilon$ splits safe "
               "from warning",
               "再由 $p^{0}_{\\mathrm{hit}} \\leq \\varepsilon$ 区分安全与预警"),
             fontsize=6.0, color=S.MUTED, ha="center", va="center", zorder=10,
             clip_on=False)

    axd.set_xlabel(T("comfort attainable safety level $A_c$",
                     "舒适动作集可达安全水平 $A_c$"), fontsize=7.0,
                   labelpad=1.8)
    axd.set_ylabel(T("emergency attainable safety level $A_e$",
                     "紧急动作集可达安全水平 $A_e$"), fontsize=7.0,
                   labelpad=1.8)
    axd.tick_params(labelsize=6.2, length=2.4, pad=1.6)
    axd.set_xticks([0, 0.5, 1.0])
    axd.set_yticks([0, 0.5, 1.0])
    for s in axd.spines.values():
        s.set_color(S.GRID)

    ax.text(0.825, 0.018,
            T("severity increases safe $\\to$ warning $\\to$ danger "
              "$\\to$ unavoidable; no per-scenario threshold tuning",
              "严重度递增：安全 $\\to$ 预警 $\\to$ 危险 $\\to$ 不可规避；无需逐场景调阈值"),
            ha="center", va="center", fontsize=6.4, color=S.MUTED)


# ================================================================== 入口

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="runs/figs")
    ap.add_argument("--lang", default="en", choices=("en", "zh", "both"))
    a = ap.parse_args()
    langs = ("en", "zh") if a.lang == "both" else (a.lang,)
    for lang in langs:
        S.apply(lang)
        i18n.set_lang(lang)
        fig_framework(a.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
