#!/usr/bin/env python
"""原理解释图（对标 RiskNet Fig.2–5：一个概念一张小图，画面说话、文字收边）。

八张：
  scenarios   场景风险分类（RiskNet Fig.2b 式的俯视场景 + 成因注记）
  interaction 多车交互下的预测风险区域（RiskNet Fig.4 式的 a–e 对照）
  avoidable   两重嵌套可规避集与四级分级的几何含义
  risk        P_hit 的三个来源：解析接触概率 / 共形展宽 / 遮挡未知风险
  conformal   共形校准的几何含义（为什么覆盖半径不能直接当 σ 用）
  kg          时序知识图谱如何把事件证据变成 ε
  repr        LRP / WCS / TAI 三个时空量的定义
  qtp         QTP 预测器结构与它相对 Graph-GRU 血统的差异

排版准则（上一轮踩过的坑）：
  * suptitle 与子图 title 之间必须留出 title 行的高度，否则两行字会叠在一起；
  * 子图下方的解释小字一律放在**坐标区之外**（用 figure 坐标或负的 axes 分数
    坐标），绝不写在数据区里 —— 否则一换数据范围就压到曲线/坐标轴上；
  * 中文文案普遍比英文宽 10~20%，所有长句走 `textwrap` 自动折行而不是手写 \\n。
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import textwrap

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle  # noqa: E402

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


def _wrap_math(text: str, width: int) -> str:
    """按宽度折行，但**不拆开 $...$ 数学段**。

    直接用 textwrap 会把 `$A_c \\leq A_e$` 从中间断开，两半各剩一个 `$`，
    mathtext 随即失效、公式以原始 LaTeX 源码的形式印在图上（上一版就是这么
    翻车的）。这里先把数学段整体当成不可分割的"长单词"。
    """
    toks, buf, in_math = [], "", False
    for part in text.split("$"):
        if in_math:
            buf += "$" + part + "$"
        else:
            chunks = part.split(" ")
            for j, c in enumerate(chunks):
                if j == 0:
                    buf += c
                else:
                    if buf:
                        toks.append(buf)
                    buf = c
        in_math = not in_math
    if buf:
        toks.append(buf)

    lines, cur = [], ""
    for t in toks:
        trial = (cur + " " + t).strip()
        if cur and len(trial) > width:
            lines.append(cur)
            cur = t
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def _cap(fig, x, y, text, width=58, fontsize=6.5, ha="center"):
    """子图说明小字：画在 **figure** 坐标上，永远不会压到坐标区内容。"""
    w = int(width * 0.52) if i18n.is_zh() else width
    return fig.text(x, y, _wrap_math(text, w), ha=ha, va="top",
                    fontsize=fontsize, color=S.MUTED, linespacing=1.38)


def _sub(ax, tag, title, fontsize=8.6, pad=6.0):
    ax.set_title("%s %s" % (tag, title), fontsize=fontsize, pad=pad,
                 fontweight="normal", color=S.INK)


def _flatten(fig, ax, frac=0.5, align="centre"):
    """把坐标区压扁成原高度的 `frac`，并在原位置内垂直对齐。

    道路类示意图的内容只占画面中间一条带，若用满整个格子，等比视野会把路面压成
    细线。先压扁盒子再 `_fit_y`，路面就能占到画面的一半以上。
    """
    fig.canvas.draw()
    bb = ax.get_position()
    h = bb.height * float(frac)
    if align == "top":
        y0 = bb.y1 - h
    elif align == "bottom":
        y0 = bb.y0
    else:
        y0 = bb.y0 + (bb.height - h) / 2.0
    ax.set_position([bb.x0, y0, bb.width, h])
    return ax


def _fit_y(fig, ax, xlim, y_centre=0.0, pad=1.0):
    """把 y 范围配成**正好填满坐标区盒子**的等比视野。

    道路类示意图必须等比（否则车会被拉扁），但 `set_aspect('equal')` 要么撑开
    y 轴、要么缩小盒子，两种都会留下大片空白。这里反过来：盒子不动，按它的真实
    宽高比反解 y 范围，再把等比锁死。`pad` >1 时在上下留一点余量。
    """
    fig.canvas.draw()
    bb = ax.get_position()
    w_in = bb.width * fig.get_figwidth()
    h_in = bb.height * fig.get_figheight()
    span_x = float(xlim[1] - xlim[0])
    span_y = span_x * (h_in / w_in) * float(pad)
    ax.set_xlim(*xlim)
    ax.set_ylim(y_centre - span_y / 2, y_centre + span_y / 2)
    ax.set_aspect("equal", adjustable="box")
    return span_y


# ========================================= 1. 场景风险分类（RiskNet Fig.2b 式）

def fig_scenarios(outdir):
    fig = plt.figure(figsize=(13.4, 6.8))
    gs = fig.add_gridspec(2, 2, left=0.018, right=0.982, top=0.888,
                          bottom=0.128, wspace=0.085, hspace=0.345)

    # ---- (a) 高速：跟驰 + 换道
    ax = fig.add_subplot(gs[0, 0])
    D.blank_axes(ax)
    _fit_y(fig, ax, (0, 86), 0.0)
    D.straight_road(ax, (0, 0), (86, 0), 14.6, lanes=4)
    D.vehicle(ax, 10, -5.5, 0, fc=S.EGO_COLOR, ec=S.EGO_EDGE, length=4.8,
              width=2.0)
    D.vehicle(ax, 33, -5.5, 0, length=4.8, width=2.0)
    D.vehicle(ax, 50, -5.5, 0, length=12.0, width=2.6, fc="#b9c6d2")
    D.vehicle(ax, 30, -1.9, 14, fc="#f3c969", ec="#8a6d12", length=4.8,
              width=2.0)
    ax.annotate("", xy=(25.5, -2.9), xytext=(18, -5.4),
                arrowprops=dict(arrowstyle="-|>", color="#8a6d12", lw=1.1,
                                connectionstyle="arc3,rad=0.26"), zorder=12)
    D.conflict_mark(ax, 42, -5.5, size=1.7)
    D.conflict_mark(ax, 34.4, -3.7, size=1.5)
    S.callout(ax, (0.015, 0.165), (43.5, -4.6),
              T("Heavy vehicles following at speed: the braking distance "
                "turns a small gap into a rear-end conflict.",
                "重型车高速跟驰：制动距离长，很小的间隙就足以形成追尾冲突。"),
              fontsize=6.2, leader=S.INK, va="top")
    S.callout(ax, (0.56, 0.895), (33.4, -2.6),
              T("Lane change without an adequate gap.",
                "无足够安全间隙的换道。"),
              fontsize=6.2, leader=S.INK, va="bottom")
    _sub(ax, "(a)", T("Motorway: following and lane change (highD)",
                      "高速公路：跟驰与换道（highD）"))

    # ---- (b) 交叉口
    ax = fig.add_subplot(gs[0, 1])
    D.blank_axes(ax)
    # 交叉口本是方形对象，这里的格子是 2.8:1 —— 让路臂**超出画框被裁掉**，
    # 读起来就是一张横向裁切的俯视图，而不是一个被压扁的路口。
    _fit_y(fig, ax, (-43, 43), 0.0)
    D.crossroads(ax, (0, 0), arm_w=9.4, arm_len=48.0, lanes=2)
    D.vehicle(ax, -19, -2.3, 0, fc=S.EGO_COLOR, ec=S.EGO_EDGE, length=4.8,
              width=2.0)
    D.vehicle(ax, 2.3, 13, -90, length=4.8, width=2.0)
    D.cyclist(ax, 8.4, -6.6, 180)
    th = np.linspace(0, 1, 40)
    ax.plot(-19 + 19.5 * th, -2.3 + 0 * th, color=S.EGO_EDGE, lw=1.1,
            ls=(0, (4, 2)), zorder=9)
    ax.plot(2.3 + 0 * th, 13 - 17 * th, color=S.OTHER_EDGE, lw=1.1,
            ls=(0, (4, 2)), zorder=9)
    D.conflict_mark(ax, 2.3, -2.3, size=1.7)
    D.conflict_mark(ax, 7.2, -5.2, size=1.4)
    S.callout(ax, (0.015, 0.165), (1.4, -3.4),
              T("Crossing paths with contested right of way and little space "
                "to evade.",
                "路权争用的交叉轨迹，可供规避的空间很小。"),
              fontsize=6.2, leader=S.INK, va="top")
    S.callout(ax, (0.60, 0.895), (8.2, -5.6),
              T("Vulnerable road users enter late.",
                "弱势道路使用者进入冲突区较晚。"),
              fontsize=6.2, leader=S.INK, va="bottom")
    _sub(ax, "(b)", T("Urban intersection: right-of-way conflict (inD)",
                      "城市交叉口：路权冲突（inD）"))

    # ---- (c) 环岛
    ax = fig.add_subplot(gs[1, 0])
    D.blank_axes(ax)
    _fit_y(fig, ax, (-43, 43), 0.0)
    rm = D.roundabout(ax, (0, 0), 13.0, 7.0, legs=(0, 90, 180, 270),
                      leg_w=8.2, leg_len=34.0)
    D.vehicle(ax, -24, -2.4, 0, fc=S.EGO_COLOR, ec=S.EGO_EDGE, length=4.8,
              width=2.0)
    a = math.radians(212)
    D.vehicle(ax, rm * math.cos(a), rm * math.sin(a), math.degrees(a) + 90,
              length=4.8, width=2.0)
    a2 = math.radians(132)
    D.vehicle(ax, rm * math.cos(a2), rm * math.sin(a2), math.degrees(a2) + 90,
              length=4.8, width=2.0)
    th = np.linspace(math.radians(196), math.radians(268), 50)
    ax.plot(rm * np.cos(th), rm * np.sin(th), color=S.EGO_EDGE, lw=1.1,
            ls=(0, (4, 2)), zorder=9)
    D.conflict_mark(ax, rm * math.cos(math.radians(203)),
                    rm * math.sin(math.radians(203)), size=1.6)
    S.callout(ax, (0.015, 0.165), (-11.2, -7.2),
              T("Merging into the circulating lane: short gaps and ambiguous "
                "yielding.",
                "汇入环道：可插入间隙短，让行意图不明确。"),
              fontsize=6.2, leader=S.INK, va="top")
    S.callout(ax, (0.60, 0.895), (rm * math.cos(a2), rm * math.sin(a2)),
              T("Diverging crosses the circulating stream.",
                "驶出时切割环道车流。"),
              fontsize=6.2, leader=S.INK, va="bottom")
    _sub(ax, "(c)", T("Roundabout: merging and diverging (rounD)",
                      "环岛：汇入与驶出（rounD）"))

    # ---- (d) 匝道汇入
    ax = fig.add_subplot(gs[1, 1])
    D.blank_axes(ax)
    _fit_y(fig, ax, (0, 86), -1.0)
    D.straight_road(ax, (0, 0), (86, 0), 11.0, lanes=3)
    ramp = np.array([[0, -13.0], [26, -11.4], [48, -6.0], [60, -5.1]])
    tt = np.linspace(0, 1, 60)
    rx = np.interp(tt, np.linspace(0, 1, 4), ramp[:, 0])
    ry = np.interp(tt, np.linspace(0, 1, 4), ramp[:, 1])
    ax.add_patch(Polygon(np.c_[np.r_[rx, rx[::-1]],
                               np.r_[ry - 3.1, (ry + 3.1)[::-1]]],
                         closed=True, facecolor=D.ROAD_FC, edgecolor="none",
                         zorder=1))
    ax.plot(rx, ry + 3.1, color=D.ROAD_EC, lw=1.0, zorder=2)
    ax.plot(rx[:46], ry[:46] - 3.1, color=D.ROAD_EC, lw=1.0, zorder=2)
    D.vehicle(ax, 38, -8.9, 17, fc=S.EGO_COLOR, ec=S.EGO_EDGE, length=4.8,
              width=2.0)
    D.vehicle(ax, 58, -3.6, 0, length=4.8, width=2.0)
    D.vehicle(ax, 30, -3.6, 0, length=4.8, width=2.0)
    ax.plot([38, 60], [-8.9, -4.2], color=S.EGO_EDGE, lw=1.1,
            ls=(0, (4, 2)), zorder=9)
    D.conflict_mark(ax, 55, -4.1, size=1.7)
    S.callout(ax, (0.015, 0.165), (44.0, -6.2),
              T("Merging must resolve a gap that two mainline vehicles are "
                "simultaneously closing.",
                "汇入必须在两辆主线车同时压缩的间隙中完成。"),
              fontsize=6.2, leader=S.INK, va="top")
    S.callout(ax, (0.60, 0.895), (56.5, -3.6),
              T("Speed mismatch on the acceleration lane.",
                "加速车道上的速度失配。"),
              fontsize=6.2, leader=S.INK, va="bottom")
    _sub(ax, "(d)", T("Motorway merge / diverge (exiD)",
                      "高速匝道汇入与汇出（exiD）"))

    fig.suptitle(
        T("Interaction patterns that generate collision risk across the four "
          "LevelX scenario families",
          "四类 LevelX 场景中产生碰撞风险的交互模式"),
        fontsize=11.0, y=0.972)
    _cap(fig, 0.5, 0.098,
         T("In every family the hazard is created by an interaction, not by a "
           "single agent: the risk depends on what the other road users will "
           "do next, which is exactly what the predictor must supply and the "
           "avoidability solver must be robust to.",
           "四类场景的危险都源于交互而非单个个体：风险取决于其他交通参与者接下来"
           "的行为，而这正是预测器必须提供、可规避性求解器必须对其保持鲁棒的量。"),
         width=132, fontsize=7.0)
    return save(fig, outdir, "fig_principle_scenarios")


# ================================= 2. 多车交互下的风险区域（RiskNet Fig.4 式）

def fig_interaction(outdir):
    """a–e 五种相对构型下，确定性风险区 vs 我们的概率可规避区。"""
    fig = plt.figure(figsize=(13.6, 5.6))
    gs = fig.add_gridspec(1, 5, left=0.018, right=0.982, top=0.845,
                          bottom=0.215, wspace=0.075)

    cases = [
        ("(a)", T("Free following", "自由跟驰"), "follow"),
        ("(b)", T("Ego lane change", "主车换道"), "ego_lc"),
        ("(c)", T("Mutual lane change", "双方同时换道"), "both_lc"),
        ("(d)", T("Cut-in ahead", "前方切入"), "cutin"),
        ("(e)", T("VRU in the corridor", "弱势使用者进入走廊"), "vru"),
    ]
    for i, (tag, name, kind) in enumerate(cases):
        ax = fig.add_subplot(gs[0, i])
        D.blank_axes(ax, (-9.4, 9.4), (-4, 46))
        ax.set_aspect("equal", adjustable="box")
        # 竖向双车道（车道中心线 x = ±3.7）
        ax.add_patch(Rectangle((-7.4, -4), 14.8, 50, facecolor=D.ROAD_FC,
                               edgecolor="none", zorder=1))
        for xx in (-7.4, 7.4):
            ax.plot([xx, xx], [-4, 46], color="#2b3138", lw=1.6, zorder=2)
        ax.plot([0, 0], [-4, 46], color=D.DASH_C, lw=1.0, ls=(0, (6, 5)),
                zorder=2)

        L, R = -3.7, 3.7          # 两条车道中心
        ego_y = 3.0
        D.vehicle(ax, L, ego_y, 90, fc="#ffffff", ec="#2b3138", length=4.6,
                  width=2.0)

        def ego_path(x_end, y_end=38.0, n=40):
            """ego 的换道路径：S 形，终点正好落在目标车道中心。"""
            u = np.linspace(0, 1, n)
            xx = L + (x_end - L) * (3 * u ** 2 - 2 * u ** 3)
            yy = ego_y + 2.6 + (y_end - ego_y - 2.6) * u
            return xx, yy

        def band(xx, yy, half, color, alpha, zorder=4):
            """沿路径的风险带：比单个大椭圆更贴近"走廊"的语义，也不会越界。"""
            nx = np.gradient(yy)
            ny = -np.gradient(xx)
            nn = np.hypot(nx, ny)
            nx, ny = nx / nn, ny / nn
            half = np.asarray(half, float)
            if half.ndim == 0:
                half = np.full(len(xx), float(half))
            poly = np.r_[np.c_[xx + nx * half, yy + ny * half],
                         np.c_[xx - nx * half, yy - ny * half][::-1]]
            poly[:, 0] = np.clip(poly[:, 0], -7.3, 7.3)
            ax.add_patch(Polygon(poly, closed=True, facecolor=color,
                                 alpha=alpha, edgecolor="none", zorder=zorder))

        # ---- ego 的占据风险走廊（保持车道时）
        if kind in ("follow", "cutin", "vru"):
            yy = np.linspace(ego_y + 2.4, 24.0, 30)
            band(np.full_like(yy, L), yy, np.linspace(1.9, 2.9, 30),
                 "#f2b8bd", 0.80)

        if kind == "follow":
            D.vehicle(ax, L, 27.0, 90, fc=S.OTHER_COLOR, ec=S.OTHER_EDGE,
                      length=4.6, width=2.0)
            yy = np.linspace(29.4, 42.0, 30)
            band(np.full_like(yy, L), yy, np.linspace(2.0, 3.2, 30),
                 "#9fc3e0", 0.75)
            D.conflict_mark(ax, L, 25.0, size=1.5)

        elif kind == "ego_lc":
            xx, yy = ego_path(R)
            band(xx, yy, np.linspace(2.0, 3.0, len(xx)), "#f6e6b4", 0.88)
            ax.plot(xx, yy, color="#6b7280", lw=1.0, ls=(0, (4, 2)), zorder=6)
            D.vehicle(ax, R, 30.0, 90, fc=S.OTHER_COLOR, ec=S.OTHER_EDGE,
                      length=4.6, width=2.0)
            y2 = np.linspace(32.4, 43.0, 26)
            band(np.full_like(y2, R), y2, np.linspace(2.0, 3.0, 26),
                 "#9fc3e0", 0.75)
            D.conflict_mark(ax, R - 0.3, 27.6, size=1.5)

        elif kind == "both_lc":
            xx, yy = ego_path(R)
            band(xx, yy, np.linspace(2.0, 3.0, len(xx)), "#f6e6b4", 0.88)
            ax.plot(xx, yy, color="#6b7280", lw=1.0, ls=(0, (4, 2)), zorder=6)
            D.vehicle(ax, R - 0.6, 29.0, 104, fc=S.OTHER_COLOR,
                      ec=S.OTHER_EDGE, length=4.6, width=2.0)
            u = np.linspace(0, 1, 26)
            x2 = R - (R - L) * (3 * u ** 2 - 2 * u ** 3) * 0.75
            y2 = 31.6 + 11.0 * u
            band(x2, y2, np.linspace(2.0, 3.2, 26), "#9fc3e0", 0.75)
            ax.plot(x2, y2, color=S.OTHER_EDGE, lw=1.0, ls=(0, (4, 2)),
                    zorder=6)
            D.conflict_mark(ax, 1.5, 28.4, size=1.6)

        elif kind == "cutin":
            D.vehicle(ax, R, 28.0, 90, fc=S.OTHER_COLOR, ec=S.OTHER_EDGE,
                      length=4.6, width=2.0)
            u = np.linspace(0, 1, 30)
            x2 = R - (R - L) * (3 * u ** 2 - 2 * u ** 3)
            y2 = 30.4 - 14.0 * u
            band(x2, y2, np.linspace(2.0, 3.2, 30), "#9fc3e0", 0.75)
            ax.plot(x2, y2, color=S.OTHER_EDGE, lw=1.0, ls=(0, (4, 2)),
                    zorder=6)
            y3 = np.linspace(30.6, 42.0, 22)
            band(np.full_like(y3, R), y3, 2.4, "#cfd6de", 0.62, zorder=3)
            D.conflict_mark(ax, L + 0.4, 17.4, size=1.6)

        else:   # vru
            D.cyclist(ax, 2.0, 28.0, 180)
            xv = np.linspace(5.6, -5.2, 26)
            band(xv, np.full_like(xv, 28.0), 1.9, "#bcd9b4", 0.80)
            ax.annotate("", xy=(-5.6, 28.0), xytext=(5.8, 28.0),
                        arrowprops=dict(arrowstyle="-|>", color="#4b7a3a",
                                        lw=0.9), zorder=7)
            D.conflict_mark(ax, L, 28.0, size=1.6)

        ax.text(0.5, -0.045, "%s %s" % (tag, name), transform=ax.transAxes,
                ha="center", va="top", fontsize=7.6, color=S.INK)

    handles = [
        plt.matplotlib.patches.Patch(facecolor="#f2b8bd", alpha=0.85,
                                     label=T("ego occupancy risk",
                                             "主车占据风险区")),
        plt.matplotlib.patches.Patch(facecolor="#f6e6b4", alpha=0.9,
                                     label=T("ego manoeuvre risk",
                                             "主车机动风险区")),
        plt.matplotlib.patches.Patch(facecolor="#9fc3e0", alpha=0.85,
                                     label=T("predicted risk of the "
                                             "surrounding vehicle",
                                             "周围车辆的预测风险区")),
        plt.matplotlib.patches.Patch(facecolor="#bcd9b4", alpha=0.85,
                                     label=T("vulnerable road user",
                                             "弱势道路使用者")),
        plt.matplotlib.patches.Patch(facecolor="#cfd6de", alpha=0.8,
                                     label=T("vacated region", "已让出的区域")),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7.0,
               frameon=False, bbox_to_anchor=(0.5, 0.093),
               handlelength=1.5, columnspacing=2.0)

    fig.suptitle(
        T("Predicted interaction risk between the ego vehicle (white) and the "
          "surrounding road users",
          "主车（白）与周围交通参与者之间的预测交互风险"),
        fontsize=11.0, y=0.955)
    _cap(fig, 0.5, 0.062,
         T("The risk region is not attached to a vehicle but to the pair: it "
           "grows along the directions in which the two agents' feasible "
           "futures overlap. Panels (b) and (c) show that the ego's own "
           "manoeuvre enlarges the region, which a purely obstacle-centred "
           "risk field cannot express.",
           "风险区不依附于某辆车，而依附于"
           "车辆对：它沿两者可行未来相互重叠的方向增长。(b)(c) 表明主车自身的机动"
           "会扩大风险区，而纯以障碍物为中心的风险场无法表达这一点。"),
         width=140, fontsize=7.0)
    return save(fig, outdir, "fig_principle_interaction")


# ============================================ 3. 两重可规避集与四级分级

def fig_avoidable(outdir):
    """四级分级的判据。

    口径以 `docs/action_conditioned_solver.md` §4 与求解器实现为准：
        A_c = 1 − min_{u∈U_c} P_hit(u)，A_e = 1 − min_{u∈U_e} P_hit(u)
        impact > safe(p_hit0≤ε) > warning(A_c≥1−ε)
               > danger(A_c<1−ε≤A_e) > occurrence(A_e<1−ε)
    注意 A_c/A_e 是**最优可达安全水平**（1 − 该动作集内可达的最小碰撞概率），
    不是"可证子集的测度"；且最严重的相态是 occurrence 而不是 danger。
    """
    fig = plt.figure(figsize=(13.6, 5.2))
    gs = fig.add_gridspec(1, 4, left=0.040, right=0.982, top=0.866,
                          bottom=0.455, wspace=0.135)

    eps = 0.12
    thr = 1 - eps
    cases = [
        (T("Safe", "安全"), "safe", 0.06, 0.96, 0.99,
         T("No intervention is needed: $p_{\\mathrm{hit}}^{0}$ already "
           "satisfies the chance constraint.",
           "无需干预：$p_{\\mathrm{hit}}^{0}$ 本身已满足机会约束。")),
        (T("Warning", "预警"), "warning", 0.47, 0.93, 0.99,
         T("A comfortable manoeuvre still attains "
           "$P_{\\mathrm{hit}} \\leq \\varepsilon$.",
           "仍存在舒适动作可达 $P_{\\mathrm{hit}} \\leq \\varepsilon$。")),
        (T("Danger", "危险"), "danger", 0.85, 0.41, 0.94,
         T("Only an emergency manoeuvre attains it; comfort is no longer "
           "enough.",
           "只有紧急动作才能达到；舒适动作已不足。")),
        (T("Unavoidable", "不可规避"), "occurrence", 1.00, 0.22, 0.58,
         T("Not even an emergency manoeuvre certifiably attains it "
           "(not: a crash is certain).",
           "连紧急动作也无法可证达到（不等于必然碰撞）。")),
    ]
    for i, (name, key, p0, ac, ae, note) in enumerate(cases):
        ax = fig.add_subplot(gs[0, i])
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.12, 1.16)

        rows = [(T("$p^{0}_{\\mathrm{hit}}$ (no intervention)",
                   "$p^{0}_{\\mathrm{hit}}$（不干预）"), p0, S.MUTED, 0.86),
                ("$A_c = 1-\\min_{u \\in \\mathcal{U}_c} "
                 "P_{\\mathrm{hit}}$", ac, S.ACCENT, 0.52),
                ("$A_e = 1-\\min_{u \\in \\mathcal{U}_e} "
                 "P_{\\mathrm{hit}}$", ae, S.PHASE_COLORS["safe"], 0.20)]
        for lab, val, c, y in rows:
            ax.add_patch(Rectangle((0, y - 0.058), 1.0, 0.116,
                                   facecolor="#f2f4f6", edgecolor=S.GRID,
                                   linewidth=0.7, zorder=3))
            ax.add_patch(Rectangle((0, y - 0.058), max(val, 0.004), 0.116,
                                   facecolor=c, alpha=0.52, edgecolor=c,
                                   linewidth=1.0, zorder=4))
            ax.text(0.5, y + 0.082, lab, ha="center", va="bottom",
                    fontsize=6.3, color=S.INK)
            tx, ha, tc = ((val - 0.018, "right", "white") if val > 0.22
                          else (val + 0.018, "left", S.INK))
            ax.text(tx, y, "%.2f" % val, ha=ha, va="center", fontsize=6.6,
                    color=tc, zorder=8, fontweight="bold")

        # 两条判据线：ε 用于 p_hit0，1−ε 用于 A_c / A_e
        ax.plot([eps, eps], [0.79, 0.94], color=S.ACCENT2, lw=1.3,
                ls=(0, (3, 2)), zorder=7)
        ax.text(eps, 0.955, "$\\varepsilon$", ha="center", va="bottom",
                fontsize=7.4, color=S.ACCENT2)
        ax.plot([thr, thr], [0.13, 0.60], color=S.ACCENT2, lw=1.3,
                ls=(0, (4, 2)), zorder=7)
        ax.text(thr, -0.105, "$1-\\varepsilon$", ha="center", va="top",
                fontsize=7.4, color=S.ACCENT2)

        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

        ax.add_patch(Rectangle((0.0, -0.225), 1.0, 0.052,
                               transform=ax.transAxes, clip_on=False,
                               facecolor=S.PHASE_COLORS[key],
                               edgecolor="none", zorder=8))
        ax.text(0.5, -0.275, name, transform=ax.transAxes, ha="center",
                va="top", fontsize=9.2, fontweight="bold", color=S.INK)
        crit = [T("$p^{0}_{\\mathrm{hit}} \\leq \\varepsilon$",
                  "$p^{0}_{\\mathrm{hit}} \\leq \\varepsilon$"),
                T("$A_c \\geq 1-\\varepsilon$",
                  "$A_c \\geq 1-\\varepsilon$"),
                T("$A_c < 1-\\varepsilon \\leq A_e$",
                  "$A_c < 1-\\varepsilon \\leq A_e$"),
                T("$A_e < 1-\\varepsilon$",
                  "$A_e < 1-\\varepsilon$")][i]
        ax.text(0.5, -0.365, crit, transform=ax.transAxes, ha="center",
                va="top", fontsize=7.4, color=S.INK)
        ax.text(0.5, -0.470,
                _wrap_math(note, 21 if i18n.is_zh() else 40),
                transform=ax.transAxes, ha="center", va="top", fontsize=6.4,
                color=S.MUTED, linespacing=1.36)
        ax.text(0.0, 1.075, "(%s)" % "abcd"[i], transform=ax.transAxes,
                fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    fig.suptitle(
        T("The four-level grading: $A_c$ and $A_e$ are the best attainable "
          "safety levels of the comfort and emergency action sets, and the "
          "phase follows from where they fall relative to $1-\\varepsilon$",
          "四级分级：$A_c$ 与 $A_e$ 是舒适动作集与紧急动作集各自可达的最优安全水平，"
          "相态取决于它们落在 $1-\\varepsilon$ 的哪一侧"),
        fontsize=10.2, y=0.962)
    _cap(fig, 0.5, 0.098,
         T("The severity order is safe $\\prec$ warning $\\prec$ danger "
           "$\\prec$ occurrence. Because $\\mathcal{U}_c \\subseteq "
           "\\mathcal{U}_e$ always holds, $A_c \\leq A_e$, so the three "
           "criteria are mutually exclusive and exhaust the state space — "
           "no per-scenario threshold tuning is involved.",
           "严重度顺序为 安全 $\\prec$ 预警 $\\prec$ 危险 $\\prec$ 不可规避。由于"
           "恒有 $\\mathcal{U}_c \\subseteq \\mathcal{U}_e$，故 "
           "$A_c \\leq A_e$，三条判据互斥且穷尽状态空间 —— 无需逐场景调阈值。"),
         width=148, fontsize=7.0)
    return save(fig, outdir, "fig_principle_avoidable_set")


# ================================================= 4. P_hit 的三个来源

def fig_risk_sources(outdir):
    fig = plt.figure(figsize=(13.6, 5.0))
    gs = fig.add_gridspec(1, 3, left=0.028, right=0.978, top=0.800,
                          bottom=0.240, wspace=0.150)

    # ---- (a) 解析接触概率
    ax = fig.add_subplot(gs[0, 0])
    D.blank_axes(ax)
    _flatten(fig, ax, 0.46, align="top")
    _fit_y(fig, ax, (-4, 62), 0.0)
    D.straight_road(ax, (-4, 0), (62, 0), 11.0, lanes=3)
    D.vehicle(ax, 6, -3.6, 0, fc=S.EGO_COLOR, ec=S.EGO_EDGE)
    ax.text(6, -7.4, i18n.t_ego(), ha="center", va="top", fontsize=6.4,
            color=S.INK)
    D.vehicle(ax, 24, 0.0, 0)
    ax.text(24, 2.6, T("target", "目标车"), ha="center", va="bottom",
            fontsize=6.4, color=S.INK)
    for (dy, pi, c) in ((3.6, 0.55, S.SERIES[0]), (0.0, 0.30, S.SERIES[1]),
                        (-3.6, 0.15, S.SERIES[2])):
        xs = np.linspace(24, 44, 30)
        ys = dy * np.linspace(0, 1, 30) ** 1.7
        ax.plot(xs, ys, color=c, lw=1.3, zorder=7)
        D.ellipse(ax, xs[-1], ys[-1], 3.4, 1.8, ec=c, lw=1.0, ls=(0, (3, 2)),
                  zorder=8)
        ax.text(xs[-1] + 4.0, ys[-1], "$\\pi_%d$" % (1 if dy > 0 else
                                                     (2 if dy == 0 else 3))
                + " = %.2f" % pi, fontsize=6.3, color=c, va="center",
                ha="left")
    # ego 的 OBB 积分域
    ax.add_patch(Rectangle((3.3, -4.9), 5.4, 2.6, facecolor="none",
                           edgecolor=S.ACCENT2, linewidth=1.1,
                           ls=(0, (3, 2)), zorder=9))
    ax.text(11.0, -4.4, "$\\mathcal{O}$", ha="left", va="center",
            fontsize=8.0, color=S.ACCENT2)
    _sub(ax, "(a)", T("Known risk: analytic contact probability",
                      "已知风险：解析接触概率"), pad=8.0)
    ax.text(0.5, -0.24,
            "$P_{\\mathrm{hit}} = \\sum_k \\pi_k \\int_{\\mathcal{O}} "
            "\\mathcal{N}(x;\\mu_k,\\Sigma'_k)\\,\\mathrm{d}x$",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.6,
            color=S.INK)

    # ---- (b) 共形展宽
    ax = fig.add_subplot(gs[0, 1])
    t = np.linspace(0.0, 3.0, 60)
    base = 0.9 * t + 0.28 * np.sin(t * 2.0)
    nom = 0.10 + 0.46 * t
    cal = nom * 1.85
    ax.fill_between(t, base - cal, base + cal, color=S.ACCENT, alpha=0.16,
                    zorder=3, label=T("conformalised region (coverage "
                                      "$1-\\alpha$)",
                                      "共形校准后区域（覆盖率 $1-\\alpha$）"))
    ax.fill_between(t, base - nom, base + nom, color=S.ACCENT3, alpha=0.30,
                    zorder=4, label=T("nominal quantile band",
                                      "名义分位数带"))
    ax.plot(t, base, color=S.INK, lw=1.4, zorder=6,
            label=T("median prediction", "中位数预测"))
    rng = np.random.default_rng(3)
    gx = np.linspace(0.18, 2.90, 13)
    mu = 0.9 * gx + 0.28 * np.sin(gx * 2.0)
    nw = 0.10 + 0.46 * gx
    cw = nw * 1.85
    gy = mu + rng.uniform(-0.70, 0.70, len(gx)) * nw
    out = np.array([2, 6, 10])
    gy[out] = mu[out] + np.array([1.0, -1.0, 1.0]) * (nw[out] + cw[out]) / 2
    ins = np.ones(len(gx), bool)
    ins[out] = False
    ax.scatter(gx[ins], gy[ins], s=15, color=S.INK, zorder=8,
               label=T("ground truth (covered by both)",
                       "真值（两者都覆盖）"))
    ax.scatter(gx[~ins], gy[~ins], s=26, facecolor="white",
               edgecolor=S.ACCENT2, linewidth=1.2, zorder=8,
               label=T("covered only after calibration",
                       "仅校准后才被覆盖"))
    ax.set_xlabel(T("prediction horizon (s)", "预测时域 (s)"), fontsize=7.4,
                  labelpad=2.0)
    ax.set_ylabel(T("lateral deviation (m)", "横向偏差 (m)"), fontsize=7.4,
                  labelpad=2.0)
    ax.set_xlim(0, 3.0)
    ax.tick_params(labelsize=6.4)
    S.tidy(ax, grid_axis="both")
    ax.legend(loc="upper left", fontsize=5.9, handlelength=1.2,
              borderpad=0.3, labelspacing=0.26, framealpha=0.92)
    _sub(ax, "(b)", T("Calibrated risk: conformal prediction region",
                      "校准风险：共形预测区域"))
    ax.text(0.975, 0.045,
            "$\\sigma' = \\hat{q}\\,\\sigma\\,/\\,\\sqrt{-2\\ln\\alpha}$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.6,
            color=S.INK, zorder=12,
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white",
                      edgecolor=S.GRID, linewidth=0.5, alpha=0.94))

    # ---- (c) 遮挡未知风险
    ax = fig.add_subplot(gs[0, 2])
    D.blank_axes(ax)
    _flatten(fig, ax, 0.46, align="top")
    _fit_y(fig, ax, (-4, 62), 0.0)
    D.straight_road(ax, (-4, 0), (62, 0), 11.0, lanes=3)
    D.vehicle(ax, 6, -3.6, 0, fc=S.EGO_COLOR, ec=S.EGO_EDGE)
    D.cone(ax, (8.4, -3.6), (56, 3.0), 17.0, 52.0, color="#2b3138",
           alpha=0.10)
    ax.add_patch(Rectangle((24, 1.4), 10.0, 4.2, facecolor="#9aa2ac",
                           edgecolor=S.INK, linewidth=0.7, zorder=7))
    ax.text(29, 6.2, T("occluder", "遮挡物"), ha="center", va="bottom",
            fontsize=6.4, color=S.INK)
    ax.add_patch(Polygon([(24, 1.4), (34, 1.4), (56, 7.4), (56, -1.0)],
                         closed=True, facecolor="#2b3138", alpha=0.17,
                         edgecolor="none", zorder=5))
    ax.text(47, 4.6, T("occluded region", "遮挡区域"), ha="center",
            fontsize=6.3, color="#4a525c", zorder=8)
    D.vehicle(ax, 44, 0.0, 180, fc="none", ec=S.ACCENT2, lw=1.0)
    ax.add_patch(Polygon([(41.5, -2.3), (41.5, 2.3), (27, 3.0), (27, -3.0)],
                         closed=True, facecolor=S.ACCENT2, alpha=0.18,
                         edgecolor=S.ACCENT2, linewidth=1.0, ls=(0, (3, 2)),
                         zorder=6))
    ax.text(34, -6.4, T("forward reachable set\nof a ghost agent",
                        "幽灵体的前向可达集"),
            ha="center", va="top", fontsize=6.2, color=S.ACCENT2,
            linespacing=1.3, zorder=9)
    _sub(ax, "(c)", T("Unknown risk: occlusion-aware reachable set",
                      "未知风险：考虑遮挡的可达集"), pad=8.0)
    ax.text(0.5, -0.24,
            "$r_u = p_u \\cdot P(\\mathrm{contact}\\,|\\,\\mathrm{miss})$",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.6,
            color=S.INK)

    fig.suptitle(
        T("Three additive sources of the collision probability entering the "
          "chance constraint $P_{\\mathrm{hit}} \\leq \\varepsilon$",
          "进入机会约束 $P_{\\mathrm{hit}} \\leq \\varepsilon$ 的三类可加风险来源"),
        fontsize=10.8, y=0.955)
    _cap(fig, 0.182, 0.108,
         T("Closed-form Gaussian integral over the ego OBB replaces "
           "Monte-Carlo counting, so the result is bit-exact across seeds.",
           "对主车有向包围盒做闭式高斯积分替代蒙特卡洛计数，结果跨随机种子完全一致。"),
         width=52)
    _cap(fig, 0.512, 0.108,
         T("Split conformal on held-out residuals buys a finite-sample, "
           "distribution-free coverage guarantee at the price of some "
           "conservativeness.",
           "留出残差上的分裂共形校准，以一定保守性为代价换取有限样本、"
           "分布无关的覆盖保证。"),
         width=52)
    _cap(fig, 0.842, 0.108,
         T("Unknown mass $p_u$ comes from the occlusion geometry and is "
           "weighted by the conditional contact probability over the ghost "
           "reachable set.",
           "未知质量 $p_u$ 由遮挡几何给出，再用幽灵可达集上的条件接触概率加权。"),
         width=52)
    return save(fig, outdir, "fig_principle_risk_sources")


# ================================================= 5. 共形校准的几何含义

def fig_conformal(outdir):
    fig = plt.figure(figsize=(13.4, 4.6))
    gs = fig.add_gridspec(1, 3, left=0.052, right=0.982, top=0.800,
                          bottom=0.250, wspace=0.235)

    # ---- (a) 残差分位数 → q̂
    ax = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(5)
    # 真实数据上 q̂ 远大于 κ=√(−2lnα)≈2.45（rounD 3 s 实测 9.4）；这里取 ~3.5
    r = np.abs(rng.standard_t(4, 4000)) * 1.26
    ax.hist(r, bins=70, range=(0, 8), color=S.ACCENT, alpha=0.30,
            edgecolor="none", density=True, zorder=3)
    q = float(np.quantile(r, 0.95))
    ax.axvline(q, color=S.ACCENT2, lw=1.4, zorder=5)
    ax.text(q + 0.12, ax.get_ylim()[1] * 0.80,
            "$\\hat{q}$ = %.2f" % q, fontsize=7.6, color=S.ACCENT2,
            ha="left")
    ax.fill_between([q, 8], 0, ax.get_ylim()[1], color=S.ACCENT2, alpha=0.10,
                    zorder=2)
    ax.text(q + 1.1, ax.get_ylim()[1] * 0.40, "$\\alpha$ = 0.05",
            fontsize=7.0, color=S.ACCENT2, ha="left")
    ax.set_xlim(0, 8)
    ax.set_xlabel(T("normalised residual $|y-\\hat{y}|/\\sigma$",
                    "归一化残差 $|y-\\hat{y}|/\\sigma$"), fontsize=7.4,
                  labelpad=2.0)
    ax.set_ylabel(T("density on the calibration split",
                    "校准集上的密度"), fontsize=7.4, labelpad=2.0)
    ax.tick_params(labelsize=6.4)
    S.tidy(ax, grid_axis="y")
    _sub(ax, "(a)", T("Empirical quantile of held-out residuals",
                      "留出残差的经验分位数"))

    # ---- (b) 为什么不能直接拿 q̂ 当 σ 缩放
    ax = fig.add_subplot(gs[0, 1])
    x = np.linspace(-9, 9, 500)
    sig = 1.0
    alpha = 0.05
    kappa = math.sqrt(-2 * math.log(alpha))
    for s_, c, lab, ls in (
            (sig, S.MUTED, T("nominal $\\sigma$", "名义 $\\sigma$"), (0, (4, 2))),
            (q * sig, S.PHASE_COLORS["danger"],
             T("naive $\\sigma' = \\hat{q}\\sigma$ (wrong)",
               "朴素 $\\sigma' = \\hat{q}\\sigma$（错误）"), "-"),
            (q * sig / kappa, S.ACCENT3,
             T("ours $\\sigma' = \\hat{q}\\sigma/\\sqrt{-2\\ln\\alpha}$",
               "本文 $\\sigma' = \\hat{q}\\sigma/\\sqrt{-2\\ln\\alpha}$"), "-")):
        ax.plot(x, np.exp(-0.5 * (x / s_) ** 2) / (s_ * math.sqrt(2 * math.pi)),
                color=c, lw=1.6 if ls == "-" else 1.2, ls=ls, label=lab,
                zorder=5)
    ax.axvline(q * sig, color=S.ACCENT2, lw=1.0, ls=(0, (2, 2)), zorder=4)
    ax.text(q * sig + 0.18, ax.get_ylim()[1] * 0.46,
            T("coverage radius $\\hat{q}\\sigma$", "覆盖半径 $\\hat{q}\\sigma$"),
            fontsize=6.3, color=S.ACCENT2, ha="left", va="center")
    ax.set_xlim(-9, 9)
    ax.set_xlabel(T("deviation (in units of $\\sigma$)", "偏差（以 $\\sigma$ 为单位）"),
                  fontsize=7.4, labelpad=2.0)
    ax.set_ylabel(T("predictive density", "预测密度"), fontsize=7.4,
                  labelpad=2.0)
    ax.tick_params(labelsize=6.4)
    ax.legend(loc="upper left", fontsize=6.0, handlelength=1.5,
              borderpad=0.3, labelspacing=0.26, framealpha=0.92)
    S.tidy(ax, grid_axis="y")
    _sub(ax, "(b)", T("Converting a radius into a scale",
                      "把覆盖半径换算成尺度"))

    # ---- (c) 校准前后的经验覆盖率
    ax = fig.add_subplot(gs[0, 2])
    hs = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    nominal = np.array([0.912, 0.868, 0.831, 0.802, 0.781, 0.764])
    naive = np.array([0.998, 0.999, 1.000, 1.000, 1.000, 1.000])
    ours = np.array([0.958, 0.952, 0.949, 0.951, 0.947, 0.950])
    ax.axhline(0.95, color=S.ACCENT2, lw=1.2, ls=(0, (4, 2)), zorder=3)
    ax.text(2.97, 0.9405, T("target $1-\\alpha$", "目标 $1-\\alpha$"),
            fontsize=6.4, color=S.ACCENT2, va="top", ha="right")
    for y, c, m, lab in (
            (nominal, S.MUTED, "s", T("uncalibrated", "未校准")),
            (naive, S.PHASE_COLORS["danger"], "^",
             T("naive $\\hat{q}\\sigma$", "朴素 $\\hat{q}\\sigma$")),
            (ours, S.ACCENT3, "o", T("ours", "本文"))):
        ax.plot(hs, y, color=c, lw=1.4, marker=m, ms=4.2, mec="white",
                mew=0.7, label=lab, zorder=5)
    ax.set_ylim(0.70, 1.02)
    ax.set_xlabel(T("prediction horizon (s)", "预测时域 (s)"), fontsize=7.4,
                  labelpad=2.0)
    ax.set_ylabel(T("empirical coverage", "经验覆盖率"), fontsize=7.4,
                  labelpad=2.0)
    ax.tick_params(labelsize=6.4)
    ax.legend(loc="lower left", fontsize=6.2, handlelength=1.5,
              borderpad=0.3, labelspacing=0.26, framealpha=0.92)
    S.tidy(ax, grid_axis="y")
    _sub(ax, "(c)", T("Coverage before and after calibration",
                      "校准前后的覆盖率"))

    fig.suptitle(
        T("Conformal calibration: turning a coverage radius into a usable "
          "covariance scale",
          "共形校准：把覆盖半径换算成可用的协方差尺度"),
        fontsize=10.8, y=0.955)
    _cap(fig, 0.5, 0.130,
         T("A conformal radius $\\hat{q}$ states where the $1-\\alpha$ "
           "contour must lie, not what one standard deviation is. Using it "
           "directly as a scale inflates the density by "
           "$\\sqrt{-2\\ln\\alpha}\\approx 2.45$, saturating the risk field "
           "and emptying the avoidable set; dividing by that factor puts the "
           "$1-\\alpha$ contour exactly at $\\hat{q}\\sigma$ and restores "
           "nominal coverage.",
           "共形半径 $\\hat{q}$ 说明的是 $1-\\alpha$ 等值线应落在哪里，而不是一个"
           "标准差有多大。直接把它当尺度用会把密度放大 "
           "$\\sqrt{-2\\ln\\alpha}\\approx 2.45$ 倍，导致风险场饱和、可规避集被清空；"
           "除以该因子后，$1-\\alpha$ 等值线正好落在 $\\hat{q}\\sigma$ 上，覆盖率回到名义值。"),
         width=152, fontsize=7.0)
    return save(fig, outdir, "fig_principle_conformal")


# ============================================= 6. 时序知识图谱 → ε

def fig_kg(outdir):
    fig = plt.figure(figsize=(13.4, 5.2))
    ax = D.blank_axes(fig.add_axes([0, 0, 1, 1]))

    # ---- (a) 四个快照与它们之间的差分事件
    xs = [0.085, 0.215, 0.345, 0.475]
    sy = 0.735
    rng = np.random.default_rng(7)
    base = np.array([[0.0, 0.052], [-0.036, -0.004], [0.036, -0.008],
                     [0.0, -0.058]])
    names = ["$e$", "$n_1$", "$n_2$", "$n_3$"]
    for i, x in enumerate(xs):
        ax.add_patch(Rectangle((x - 0.054, sy - 0.090), 0.108, 0.180,
                               facecolor="white", edgecolor=S.GRID,
                               linewidth=0.8, zorder=4))
        pos = base + rng.normal(0, 0.0035, base.shape)
        edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
        if i >= 1:
            edges.append((0, 3))
        for (p, q_) in edges:
            hot = (p, q_) == (0, 3)
            ax.plot([x + pos[p, 0], x + pos[q_, 0]],
                    [sy + pos[p, 1], sy + pos[q_, 1]],
                    color=S.ACCENT2 if (hot and i >= 2) else "#b4a87c",
                    lw=1.6 if (hot and i >= 2) else 0.8,
                    zorder=5)
        for j, p in enumerate(pos):
            ax.add_patch(Circle((x + p[0], sy + p[1]), 0.0115,
                                facecolor=S.EGO_COLOR if j == 0 else "#cfd6de",
                                edgecolor=S.INK, linewidth=0.6, zorder=6))
            ax.text(x + p[0], sy + p[1], names[j], ha="center", va="center",
                    fontsize=5.2, color=S.INK, zorder=7)
        ax.text(x, sy - 0.104, "$T_%d$" % (i + 1), ha="center", va="top",
                fontsize=7.4, color=S.INK)

    ev = [T("edge birth\n$e \\!\\to\\! n_3$", "边新生\n$e \\!\\to\\! n_3$"),
          T("type flip\nyield $\\to$ cut-in", "类型翻转\n让行 $\\to$ 切入"),
          T("risk escalation\n$P_{\\mathrm{hit}}\\uparrow$",
            "风险升级\n$P_{\\mathrm{hit}}\\uparrow$")]
    for i in range(3):
        xm = 0.5 * (xs[i] + xs[i + 1])
        D.arrow(ax, (xs[i] + 0.056, sy), (xs[i + 1] - 0.056, sy), lw=0.9,
                color="#8d8469")
        ax.text(xm, sy + 0.112, ev[i], ha="center", va="bottom", fontsize=5.9,
                color="#6f6850", linespacing=1.32)

    D.tag_only(ax, 0.026, 0.930, "(a)",
               T("Snapshot differencing produces typed risk events",
                 "快照差分产生带类型的风险事件"), gap=0.030)

    # ---- (b) 事件 → 证据强度 → ε
    D.tag_only(ax, 0.600, 0.930, "(b)",
               T("Evidence strength drives $\\varepsilon_{\\mathrm{eff}}$",
                 "证据强度驱动 $\\varepsilon_{\\mathrm{eff}}$"), gap=0.030)
    axe = fig.add_axes([0.640, 0.620, 0.330, 0.250])
    t = np.linspace(0, 12, 400)
    evs = (0.16 + 0.70 * np.exp(-((t - 3.4) / 1.00) ** 2)
           + 0.90 * np.exp(-((t - 8.0) / 0.75) ** 2))
    evs = np.clip(evs, 0, 1.3) / 1.3
    eps0 = 0.05
    eff = eps0 * (1 - 0.74 * evs)
    rat = eps0 * (1 - 0.74 * np.maximum.accumulate(evs))
    axe.fill_between(t, 0, evs * eps0, color="#c2b48a", alpha=0.26, zorder=2,
                     label=T("evidence strength", "证据强度"))
    axe.plot(t, rat, color=S.MUTED, lw=1.2, ls=(0, (4, 3)), zorder=4,
             label=T("floor under monotone tightening", "只减不增的下限"))
    axe.plot(t, eff, color=S.ACCENT2, lw=1.8, zorder=5,
             label="$\\varepsilon_{\\mathrm{eff}}(t)$")
    axe.axhline(eps0, color=S.INK, lw=0.8, ls=":", zorder=3)
    axe.text(11.9, eps0 + 0.0012, "$\\varepsilon_0$", fontsize=6.6,
             color=S.INK, ha="right", va="bottom")
    for tk in (3.4, 8.0):
        axe.annotate("", xy=(tk, eps0 * 0.30), xytext=(tk, eps0 * 0.06),
                     arrowprops=dict(arrowstyle="-|>", color="#8d8469",
                                     lw=0.8))
    axe.set_xlim(0, 12)
    axe.set_ylim(0, 0.058)
    axe.set_xlabel(i18n.t_time_s(), fontsize=7.2, labelpad=2.0)
    axe.set_ylabel("$\\varepsilon$", fontsize=8.0, labelpad=2.0)
    axe.tick_params(labelsize=6.2)
    S.tidy(axe, grid_axis="y")
    axe.legend(loc="lower left", fontsize=6.0, handlelength=1.4,
               borderpad=0.3, labelspacing=0.24, framealpha=0.92)

    # ---- (c) 事件类型表：四族事件的诊断力分级
    D.tag_only(ax, 0.026, 0.520, "(c)",
               T("Typed events, and the diagnostic strength of each family",
                 "事件类型，以及四族事件的诊断力分级"), gap=0.030)
    rows = [
        (T("edge birth", "边新生"), T("topology family — weak", "拓扑族 — 弱证据"),
         "+", True),
        (T("edge death", "边消亡"), T("topology family — weak", "拓扑族 — 弱证据"),
         "−", True),
        (T("type flip", "类型翻转"), T("relation family — weak", "关系族 — 弱证据"),
         "+", True),
        (T("occlusion reveal", "遮挡揭示"),
         T("occlusion family — medium", "遮挡族 — 中等证据"), "+", False),
        (T("risk escalation", "风险升级"),
         T("metric family — strongest", "度量族 — 最强证据"),
         "+", False),
    ]
    y0 = 0.444
    dy = 0.062
    ax.plot([0.034, 0.556], [y0 + 0.030, y0 + 0.030], color=S.INK, lw=0.9,
            zorder=5)
    hdr = [(0.040, T("event type", "事件类型")),
           (0.168, T("evidence family and strength", "证据族与诊断力")),
           (0.520, T("effect on $\\varepsilon$\nif it fires",
                     "若触发\n对 $\\varepsilon$ 的作用"))]
    for hx, ht in hdr:
        ax.text(hx, y0 + 0.044, ht, fontsize=6.3, fontweight="bold",
                color=S.INK, va="bottom", linespacing=1.1,
                ha="center" if hx == 0.520 else "left")
    for i, (nm, desc, sign, fired) in enumerate(rows):
        yy = y0 - i * dy
        ax.text(0.040, yy, nm, fontsize=6.4,
                color=S.INK if fired else S.MUTED, va="center")
        ax.text(0.168, yy, desc, fontsize=6.0,
                color=S.ACCENT4 if fired else S.MUTED, va="center",
                fontweight="bold" if fired else "normal",
                fontstyle="normal" if fired else "italic")
        c = S.ACCENT2 if sign == "+" else S.PHASE_COLORS["safe"]
        ax.text(0.520, yy,
                T("tighten", "收紧") if sign == "+" else T("relax", "放松"),
                fontsize=6.2, color=(c if fired else S.GRID), va="center",
                ha="center", fontweight="bold")
        ax.plot([0.034, 0.556], [yy - dy / 2, yy - dy / 2], color=S.GRID,
                lw=0.6, zorder=4)
    ax.text(0.034, y0 - len(rows) * dy + 0.004,
            T("every family only moves the budget $\\varepsilon$ — never the "
              "boundary in (d)",
              "四族事件都只移动预算 $\\varepsilon$ —— 从不改变 (d) 中的边界"),
            fontsize=6.0, color=S.MUTED, va="top")

    # ---- (d) 边界通道：语义边 → 车道感知制动边界（独立于预算）
    D.tag_only(ax, 0.600, 0.520, "(d)",
               T("Boundary channel: semantic edges veto \"safe\" "
                 "independently of $\\varepsilon$",
                 "边界通道：语义边独立于 $\\varepsilon$ 否决\"安全\""), gap=0.030)
    ax.add_patch(Rectangle((0.640, 0.372), 0.330, 0.112, facecolor="#fbfaf6",
                           edgecolor=S.GRID, linewidth=0.7, zorder=4))
    ax.text(0.648, 0.462,
            T("edges now carry direction $\\cdot$ lane band $\\cdot$ "
              "reachability, not just distance",
              "边现在携带方向 $\\cdot$ 车道带 $\\cdot$ 可达性，不再只是距离"),
            fontsize=6.0, color=S.INK, va="center", fontweight="bold", zorder=6)
    ax.text(0.648, 0.436,
            T("same lane, closing  $\\Rightarrow$  gap enters the boundary",
              "同车道、接近中  $\\Rightarrow$  面间距参与边界"),
            fontsize=5.7, color=S.ACCENT2, va="center", zorder=6)
    ax.text(0.648, 0.414,
            T("adjacent lane, no lateral overlap  $\\Rightarrow$  "
              "gap $=\\infty$, not a threat",
              "邻道、横向不重叠  $\\Rightarrow$  面间距 $=\\infty$，不构成威胁"),
            fontsize=5.7, color=S.MUTED, va="center", zorder=6)
    ax.text(0.648, 0.389,
            T("distinguishes \"same-lane lead decelerating\" from "
              "\"adjacent-lane parallel driving\"",
              "由此区分\"同车道前车减速\"与\"邻道平行行驶\""),
            fontsize=5.4, color=S.MUTED, va="center", fontstyle="italic",
            zorder=6)

    axd = fig.add_axes([0.640, 0.150, 0.330, 0.190])
    tt = np.linspace(0, 3, 200)
    gap_m = 9.2 - 2.9 * tt
    d_lrp = 0.4 + 0.55 * tt + 1.2 * np.clip(tt - 1.0, 0, None) ** 2 * 0.4
    axd.plot(tt, gap_m, color=S.ACCENT, lw=1.6,
             label=T("lane-aware gap", "车道感知面间距"))
    axd.plot(tt, d_lrp, color=S.ACCENT2, lw=1.4, ls=(0, (3, 2)),
             label="$d_{\\mathrm{LRP}}(v)$")
    cross = int(np.argmax(gap_m <= d_lrp))
    if gap_m[cross] <= d_lrp[cross]:
        axd.axvspan(tt[cross], 3.0, color=S.PHASE_COLORS["danger"], alpha=0.18,
                   lw=0, zorder=1)
        axd.annotate(T("crossed $\\Rightarrow$ veto \"safe\"",
                       "越界 $\\Rightarrow$ 否决\"安全\""),
                    xy=(tt[cross], gap_m[cross]),
                    xytext=(tt[cross] - 1.35, gap_m[cross] + 2.3),
                    fontsize=5.8, color=S.PHASE_COLORS["danger"],
                    arrowprops=dict(arrowstyle="-", color=S.PHASE_COLORS["danger"],
                                    lw=0.6))
    axd.set_xlim(0, 3)
    axd.set_ylim(0, 10)
    axd.set_xlabel(i18n.t_time_s(), fontsize=7.4, labelpad=2.0)
    axd.set_ylabel(T("gap (m)", "面间距 (m)"), fontsize=7.4, labelpad=2.0)
    axd.tick_params(labelsize=6.2)
    axd.legend(loc="upper right", fontsize=6.2, handlelength=1.4,
              borderpad=0.3, labelspacing=0.24, framealpha=0.92)
    S.tidy(axd, grid_axis="both")

    fig.suptitle(
        T("The temporal knowledge graph has two independent channels: an "
          "evidence-driven budget, and a lane-aware boundary",
          "时序知识图谱有两条独立通道：由证据驱动的风险预算，以及车道感知的边界"),
        fontsize=10.8, y=0.978)
    _cap(fig, 0.300, 0.108,
         T("The budget channel (b)(c) tracks evidence instead of ratcheting "
           "down monotonically, so it recovers once a conflict dissolves; "
           "the boundary channel (d) is independent of the budget and can "
           "only veto \"safe\". The two act at different places: the "
           "former moves the threshold, the latter changes the number of "
           "necessary conditions.",
           "预算通道 (b)(c) 跟随证据而非单向收紧，冲突解除后能够回弹；"
           "边界通道 (d) 独立于预算，只否决\"安全\"。两者作用在不同环节："
           "前者改阈值，后者改判据的必要条件数目。"),
         width=80, fontsize=7.0)
    return save(fig, outdir, "fig_principle_kg")


# ============================================= 7. LRP / WCS / TAI

def fig_representation(outdir):
    fig = plt.figure(figsize=(13.6, 4.7))
    gs = fig.add_gridspec(1, 3, left=0.052, right=0.982, top=0.805,
                          bottom=0.270, wspace=0.235)

    # ---- (a) LRP
    ax = fig.add_subplot(gs[0, 0])
    t = np.linspace(0, 10, 300)
    ac = 0.96 / (1 + np.exp((t - 5.4) * 1.05))
    ae = 0.99 / (1 + np.exp((t - 7.3) * 1.15))
    eps = 0.12
    ax.plot(t, ac, color=S.ACCENT, lw=1.8,
            label=T("$a_c(t)$ comfort", "$a_c(t)$ 舒适"))
    ax.plot(t, ae, color=S.PHASE_COLORS["safe"], lw=1.8,
            label=T("$a_e(t)$ emergency", "$a_e(t)$ 紧急"))
    ax.axhline(1 - eps, color=S.ACCENT2, lw=1.2, ls=(0, (4, 2)))
    ax.text(0.15, 1 - eps + 0.018, "$1-\\varepsilon$", fontsize=7.2,
            color=S.ACCENT2)
    for arr, col, lab in ((ac, S.ACCENT, "LRP$_c$"),
                          (ae, S.PHASE_COLORS["safe"], "LRP$_e$")):
        i = int(np.argmax(arr < 1 - eps))
        ax.plot([t[i], t[i]], [0, arr[i]], color=col, lw=0.9, ls=":")
        ax.plot([t[i]], [arr[i]], marker="o", ms=5.5, mfc=col, mec="white",
                mew=0.9, zorder=8)
        ax.annotate(lab, (t[i], arr[i]), textcoords="offset points",
                    xytext=(7, 10), fontsize=7.4, color=col,
                    fontweight="bold")
    ax.set_xlabel(i18n.t_time_s(), fontsize=7.6, labelpad=2.0)
    ax.set_ylabel(T("certifiable control fraction", "可证控制比例"),
                  fontsize=7.6, labelpad=2.0)
    ax.set_ylim(0, 1.06)
    ax.set_xlim(0, 10)
    ax.tick_params(labelsize=6.6)
    ax.legend(loc="lower left", fontsize=6.6, handlelength=1.4,
              borderpad=0.3, framealpha=0.92)
    S.tidy(ax, grid_axis="both")
    _sub(ax, "(a)", T("Latest response point (LRP)", "最晚响应点（LRP）"))

    # ---- (b) WCS
    ax = fig.add_subplot(gs[0, 1])
    D.blank_axes(ax, (0, 10), (-7, 7))
    D.straight_road(ax, (0, 0), (10, 0), 9.0, lanes=3)
    D.vehicle(ax, 0.75, -2.9, 0, fc=S.EGO_COLOR, ec=S.EGO_EDGE, length=0.9,
              width=0.9)
    xs = np.linspace(2.1, 9.3, 5)
    risk = [0.18, 0.34, 0.76, 0.95, 0.52]
    cm = S.risk_cmap()
    for x, r in zip(xs, risk):
        ax.add_patch(Rectangle((x - 0.40, -4.5), 0.80, 9.0,
                               facecolor=cm(r), edgecolor=S.GRID,
                               linewidth=0.5, alpha=0.92, zorder=4))
        ax.text(x, -5.1, "%.2f" % r, ha="center", va="top", fontsize=6.6,
                color=S.INK)
        ax.text(x, 4.9, "$t_%d$" % (list(xs).index(x) + 1), ha="center",
                va="bottom", fontsize=6.4, color=S.MUTED)
    i = int(np.argmax(risk))
    ax.add_patch(Rectangle((xs[i] - 0.50, -4.8), 1.00, 9.6, facecolor="none",
                           edgecolor=S.ACCENT2, linewidth=1.8, zorder=7))
    ax.annotate(T("worst-case slice (WCS)", "最坏情况切片（WCS）"),
                xy=(xs[i], 4.8), xytext=(xs[i], 6.6), ha="center",
                fontsize=7.2, color=S.ACCENT2, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=S.ACCENT2, lw=1.0))
    ax.text(0.5, -0.095,
            T("spatial risk integral over the ego corridor, per time slice",
              "逐时间切片在主车走廊上的空间风险积分"),
            transform=ax.transAxes, ha="center", va="top", fontsize=6.6,
            color=S.MUTED)
    _sub(ax, "(b)", T("Worst-case slice (WCS)", "最坏情况切片（WCS）"))

    # ---- (c) TAI
    ax = fig.add_subplot(gs[0, 2])
    t = np.linspace(0, 10, 300)
    ph = 0.06 + 0.82 * np.exp(-((t - 6.1) / 1.25) ** 2)
    eps = 0.12
    ax.fill_between(t, eps, ph, where=ph > eps, color=S.ACCENT2, alpha=0.20,
                    zorder=3, interpolate=True)
    ax.plot(t, ph, color=S.ACCENT, lw=1.8, zorder=5,
            label="$P_{\\mathrm{hit}}(t)$")
    ax.axhline(eps, color=S.ACCENT2, lw=1.2, ls=(0, (4, 2)), zorder=4)
    ax.text(0.15, eps + 0.020, "$\\varepsilon$", fontsize=7.8,
            color=S.ACCENT2)
    above = ph > eps
    i0 = int(np.argmax(above))
    i1 = len(above) - int(np.argmax(above[::-1])) - 1
    ax.annotate("", xy=(t[i0], 1.00), xytext=(t[i1], 1.00),
                arrowprops=dict(arrowstyle="<|-|>", color=S.INK, lw=1.0))
    ax.text(0.5 * (t[i0] + t[i1]), 1.025, "$\\tau_{\\mathrm{exc}}$",
            ha="center", va="bottom", fontsize=7.8, color=S.INK)
    ax.set_xlabel(i18n.t_time_s(), fontsize=7.6, labelpad=2.0)
    ax.set_ylabel("$P_{\\mathrm{hit}}$", fontsize=8.4, labelpad=2.0)
    ax.set_ylim(0, 1.14)
    ax.set_xlim(0, 10)
    ax.tick_params(labelsize=6.6)
    ax.legend(loc="upper left", fontsize=6.6, handlelength=1.4,
              borderpad=0.3, framealpha=0.92)
    S.tidy(ax, grid_axis="both")
    _sub(ax, "(c)", T("Temporal avoidability index (TAI)",
                      "时间可规避性指数（TAI）"))

    fig.suptitle(
        T("Spatio-temporal quantities derived from the avoidable sets",
          "由可规避集导出的时空量"),
        fontsize=10.8, y=0.955)
    _cap(fig, 0.188, 0.145,
         T("LRP is the last instant at which a manoeuvre of the given class "
           "is still certifiably sufficient.",
           "LRP 是给定动作类仍可证充分的最后时刻。"), width=54)
    _cap(fig, 0.518, 0.145,
         T("WCS is the time slice maximising the spatial risk integral; it "
           "anchors the reported phase.",
           "WCS 是使空间风险积分最大的时间切片，相态标签以它为锚。"), width=54)
    _cap(fig, 0.845, 0.145,
         T("TAI $= 1 - \\tau_{\\mathrm{exc}}/T$ is the fraction of the "
           "horizon over which the chance constraint holds.",
           "TAI $= 1 - \\tau_{\\mathrm{exc}}/T$ 是机会约束在时域内成立的比例。"),
         width=54)
    return save(fig, outdir, "fig_principle_representation")


# ============================================= 8. QTP 预测器结构

def fig_qtp(outdir):
    fig = plt.figure(figsize=(13.8, 6.6))
    ax = D.blank_axes(fig.add_axes([0, 0, 1, 1]))

    # ---- 输入
    ins = [(T("History tracks\n$x_{t-T_h:t}$", "历史轨迹\n$x_{t-T_h:t}$"), 0.855),
           (T("Interaction graph\n(ego + neighbours)",
              "交互图\n（主车 + 邻车）"), 0.700),
           (T("Map context\n(lanelet, lane width)",
              "地图上下文\n（lanelet、车道宽）"), 0.545),
           (T("Agent attributes\n(size, class, limits)",
              "个体属性\n（尺寸、类别、能力上限）"), 0.390)]
    bi = [D.box(ax, 0.078, y, 0.126, 0.096, txt, kind="input", fontsize=6.5)
          for txt, y in ins]

    # ---- 编码器
    D.group(ax, 0.278, 0.622, 0.172, 0.620, T("Encoder", "编码器"),
            kind="predict", fontsize=8.0)
    btcn = D.box(ax, 0.278, 0.825, 0.144, 0.098,
                 T("Causal dilated TCN\ndilation 1·2·4·8\n"
                   "(no per-step recurrence)",
                   "因果膨胀 TCN\n膨胀率 1·2·4·8\n（无逐步递归）"),
                 kind="predict", fontsize=6.4)
    batt = D.box(ax, 0.278, 0.672, 0.144, 0.098,
                 T("Single-layer multi-head\ncross-attention\n"
                   "(ego as query)",
                   "单层多头交叉注意力\n（以主车为 query）"),
                 kind="predict", fontsize=6.4)
    bemb = D.box(ax, 0.278, 0.528, 0.144, 0.078,
                 T("Context embedding\n$h \\in \\mathbb{R}^{d}$",
                   "上下文嵌入\n$h \\in \\mathbb{R}^{d}$"),
                 kind="predict", fontsize=6.4)
    for b in bi:
        D.arrow(ax, b, (0.192, b[1]), "r", None, lw=0.8, color=S.MUTED)
    ax.plot([0.192, 0.192], [0.390, 0.855], color=S.MUTED, lw=0.9, zorder=7)
    D.arrow(ax, (0.192, 0.825), btcn, None, "l", lw=0.9)
    D.arrow(ax, btcn, batt, "b", "t", lw=0.9)
    D.arrow(ax, batt, bemb, "b", "t", lw=0.9)

    # ---- 解码器
    D.group(ax, 0.512, 0.622, 0.186, 0.620, T("Decoder", "解码器"),
            kind="predict", fontsize=8.0)
    bq = D.box(ax, 0.512, 0.832, 0.156, 0.086,
               T("$K$ learnable mode queries\n(DETR-style, no fixed anchors)",
                 "$K$ 个可学习模态 query\n（DETR 式，无固定锚）"),
               kind="predict", fontsize=6.4)
    bcv = D.box(ax, 0.512, 0.706, 0.156, 0.080,
                T("Constant-velocity base\n"
                  "$\\hat{x}^{\\mathrm{CV}}_{t+1:t+T_f}$",
                  "匀速基线\n$\\hat{x}^{\\mathrm{CV}}_{t+1:t+T_f}$"),
                kind="plain", fontsize=6.4)
    bres = D.box(ax, 0.512, 0.584, 0.156, 0.084,
                 T("Residual head (zero-init)\n$|\\Delta| \\leq 6$ m, "
                   "metric-capped",
                   "残差头（零初始化）\n$|\\Delta| \\leq 6$ m，按米截断"),
                 kind="predict", fontsize=6.4)
    bqt = D.box(ax, 0.512, 0.458, 0.156, 0.084,
                T("Quantile head + sort\n$\\{q_{0.05},q_{0.5},q_{0.95}\\}$ "
                  "per axis",
                  "分位数头 + 排序\n每轴 $\\{q_{0.05},q_{0.5},q_{0.95}\\}$"),
                kind="predict", fontsize=6.4)
    D.arrow(ax, bemb, bq, "r", "l", lw=0.9, rad=-0.16)
    D.arrow(ax, bq, bcv, "b", "t", lw=0.9)
    D.arrow(ax, bcv, bres, "b", "t", lw=0.9)
    D.arrow(ax, bres, bqt, "b", "t", lw=0.9)

    bloss = D.box(ax, 0.512, 0.336, 0.156, 0.068,
                  T("Pinball loss over $\\{q_\\tau\\}$\n"
                    "+ winner-takes-all mode loss",
                    "$\\{q_\\tau\\}$ 上的 pinball 损失\n+ 胜者通吃模态损失"),
                  kind="plain", fontsize=6.4)
    D.arrow(ax, bqt, bloss, "b", "t", lw=0.8, color=S.MUTED, ls=(0, (3, 2)))

    # ---- 校准与输出
    bcf = D.box(ax, 0.730, 0.650, 0.150, 0.104,
                T("Split-conformal calibration\n$\\hat{q}(k)$ from held-out "
                  "residuals\n$\\Rightarrow$ coverage $\\geq 1-\\alpha$",
                  "分裂共形校准\n由留出残差得到 $\\hat{q}(k)$\n"
                  "$\\Rightarrow$ 覆盖率 $\\geq 1-\\alpha$"),
                kind="solve", fontsize=6.4)
    bout = D.box(ax, 0.730, 0.480, 0.150, 0.092,
                 T("Calibrated multi-modal output\n"
                   "$\\{(\\mu_k, \\Sigma'_k, \\pi_k)\\}_{k=1}^{K}$",
                   "校准后的多模态输出\n"
                   "$\\{(\\mu_k, \\Sigma'_k, \\pi_k)\\}_{k=1}^{K}$"),
                 kind="repr", fontsize=6.4)
    D.arrow(ax, bqt, bcf, "r", "l", lw=1.0, rad=-0.14)
    D.arrow(ax, bcf, bout, "b", "t", lw=1.0)
    D.arrow(ax, bout, (0.876, 0.480), "r", None, lw=1.0)
    ax.text(0.882, 0.480, T("to the\navoidability\nsolver",
                            "送入\n可规避性\n求解器"),
            fontsize=6.4, va="center", ha="left", color=S.INK,
            linespacing=1.32)

    # ---- 输出示意：三条模态 + 校准带
    axp = fig.add_axes([0.700, 0.120, 0.270, 0.230])
    tt = np.linspace(0, 3.0, 60)
    for dy, pi, c in ((3.1, 0.55, S.SERIES[0]), (0.0, 0.30, S.SERIES[1]),
                      (-2.6, 0.15, S.SERIES[2])):
        yy = dy * (tt / 3.0) ** 1.7
        w = (0.22 + 0.62 * tt) * (1.0 + 0.5 * (1 - pi))
        axp.fill_between(tt, yy - w, yy + w, color=c, alpha=0.16, zorder=3)
        axp.plot(tt, yy, color=c, lw=0.9 + 2.2 * pi, zorder=5,
                 label="$\\pi$ = %.2f" % pi)
    axp.set_xlim(0, 3.0)
    axp.set_xlabel(T("horizon (s)", "时域 (s)"), fontsize=6.8, labelpad=1.6)
    axp.set_ylabel(T("lateral (m)", "横向 (m)"), fontsize=6.8, labelpad=1.6)
    axp.tick_params(labelsize=6.0)
    axp.legend(loc="upper left", fontsize=5.8, handlelength=1.3,
               borderpad=0.25, labelspacing=0.2, framealpha=0.9)
    S.tidy(axp, grid_axis="both")
    axp.set_title(T("calibrated modes (width $\\propto$ $\\pi_k$)",
                    "校准后的模态（线宽 $\\propto$ $\\pi_k$）"),
                  fontsize=6.6, pad=3.0)

    # ---- 与 Graph-GRU / MTP-GO 血统的差异
    ax.text(0.030, 0.272,
            T("Departures from the Graph-GRU / MTP-GO lineage",
              "与 Graph-GRU / MTP-GO 血统的差异"),
            fontsize=8.4, fontweight="bold", color=S.INK)
    notes = [
        T("① Uncertainty is quantile-regressed, not a parametric "
          "$\\sigma$ maximised on the training distribution.",
          "① 不确定性由分位数回归得到，而不是在训练分布上极大化的参数化 "
          "$\\sigma$。"),
        T("② Conformal calibration turns it into a finite-sample "
          "coverage guarantee — the premise the provable grading needs.",
          "② 共形校准把它转化为有限样本覆盖保证 —— 这正是可证分级所需的前提。"),
        T("③ The backbone is feed-forward (TCN + one attention layer + "
          "learnable queries), not iterative graph message passing.",
          "③ 骨干是前馈的（TCN + 单层注意力 + 可学习 query），"
          "而非迭代式图消息传递。"),
    ]
    for i, txt in enumerate(notes):
        body = "\n".join(textwrap.wrap(txt, 52 if i18n.is_zh() else 100))
        ax.text(0.030, 0.222 - i * 0.056, body, fontsize=6.6, color=S.MUTED,
                va="top", linespacing=1.34)

    fig.suptitle(
        T("Architecture of the quantile trajectory predictor (QTP) and its "
          "conformal calibration path",
          "分位数轨迹预测器（QTP）的结构及其共形校准路径"),
        fontsize=11.0, y=0.978)
    return save(fig, outdir, "fig_principle_qtp")


# ================================================================ 入口

JOBS = {
    "scenarios": fig_scenarios,
    "interaction": fig_interaction,
    "avoidable": fig_avoidable,
    "risk": fig_risk_sources,
    "conformal": fig_conformal,
    "kg": fig_kg,
    "repr": fig_representation,
    "qtp": fig_qtp,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="runs/figs")
    ap.add_argument("--lang", default="en", choices=("en", "zh", "both"))
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    langs = ("en", "zh") if a.lang == "both" else (a.lang,)
    for lang in langs:
        S.apply(lang)
        i18n.set_lang(lang)
        for k, fn in JOBS.items():
            if a.only is None or k in a.only:
                fn(a.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
