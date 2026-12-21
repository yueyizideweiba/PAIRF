"""矢量示意图的绘制基元（框架图 / 原理图共用）。

设计取向：对标 GA2AD Fig.1 与 RiskNet Fig.2–5 的观感 —— 细线、浅底色块、
直角折线连接、小号无衬线字。刻意**避免**圆角大色块 + 渐变 + emoji 这种
"幻灯片模板味"的画法。
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from . import style as S

# 功能分区底色（低饱和，打印与灰度下都能区分）
TINT = {
    "input":   ("#eef3f8", "#9db7cf"),
    "predict": ("#e9f1ec", "#8fb5a0"),
    "solve":   ("#fdf1e7", "#d9a97f"),
    "repr":    ("#f1eef7", "#a999c6"),
    "decide":  ("#fdeef0", "#cf9aa2"),
    "kg":      ("#f6f3e9", "#c2b48a"),
    "plain":   ("#f4f5f7", "#b9bec6"),
}


def box(ax, x, y, w, h, text, kind="plain", fontsize=7.0, bold=False,
        zorder=5, align="center", lw=0.9, radius=0.0, text_dy=0.0,
        alpha=1.0, edge="auto"):
    """带细边框的矩形节点。(x, y) 是**中心**，单位是 axes 分数坐标。

    直角矩形（不用圆角）：对标 DRIFT Fig.1 / RiskNet Fig.2 的工程图观感，
    圆角大色块是被明确指出的"AI 味"来源之一。`edge="auto"`（默认）把边框
    统一成深色（`S.INK`），不再跟随 `kind` 走彩色同色系边框——参考图里无论
    底色是什么，小方框的边框几乎都是黑/深灰，只有最外层大分组框才可能用
    稍深的同色系。传 `edge=None` 可以恢复旧的"同色系边框"（TINT 的第二个
    值），供需要强调分区色块的场合使用。
    """
    from matplotlib.patches import FancyBboxPatch
    fc, tint_ec = TINT.get(kind, TINT["plain"])
    ec = S.INK if edge == "auto" else (tint_ec if edge is None else edge)
    if radius and radius > 0:
        p = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                           boxstyle="round,pad=0,rounding_size=%g" % radius,
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
                           alpha=alpha)
    else:
        p = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                           boxstyle="square,pad=0",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
                           alpha=alpha)
    ax.add_patch(p)
    ax.text(x, y + text_dy, text, ha="center", va="center", fontsize=fontsize,
            zorder=zorder + 1, linespacing=1.34, color=S.INK,
            fontweight="bold" if bold else "normal")
    return (x, y, w, h)


def group(ax, x, y, w, h, title, kind="plain", fontsize=7.6, zorder=2,
          ls="-", title_loc="left"):
    """分组框（直角矩形，细同色系边框；DRIFT Fig.1 式的分区容器）。"""
    from matplotlib.patches import FancyBboxPatch
    fc, ec = TINT.get(kind, TINT["plain"])
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                       boxstyle="square,pad=0",
                       facecolor=fc, edgecolor=ec, linewidth=1.0,
                       linestyle=ls, zorder=zorder, alpha=0.55)
    ax.add_patch(p)
    if title:
        tx = x - w / 2 + 0.012 if title_loc == "left" else x
        ax.text(tx, y + h / 2 - 0.016, title,
                ha="left" if title_loc == "left" else "center", va="top",
                fontsize=fontsize, color=S.INK, fontweight="bold",
                zorder=zorder + 1)
    return (x, y, w, h)


def _anchor(b, side):
    x, y, w, h = b
    return {"l": (x - w / 2, y), "r": (x + w / 2, y),
            "t": (x, y + h / 2), "b": (x, y - h / 2),
            "c": (x, y)}[side]


def arrow(ax, src, dst, s="r", d="l", style="-|>", color=None, lw=0.9,
          rad=0.0, zorder=8, ls="-", label=None, label_dx=0.0, label_dy=0.012,
          label_fs=6.2, shrink=1.0):
    """节点间连线。src/dst 可以是 box() 返回的元组，也可以直接给坐标。"""
    color = color or S.INK
    p0 = _anchor(src, s) if isinstance(src, tuple) and len(src) == 4 else src
    p1 = _anchor(dst, d) if isinstance(dst, tuple) and len(dst) == 4 else dst
    ax.annotate("", xy=p1, xytext=p0, zorder=zorder,
                arrowprops=dict(arrowstyle=style, color=color, linewidth=lw,
                                linestyle=ls, shrinkA=shrink, shrinkB=shrink,
                                connectionstyle="arc3,rad=%g" % rad))
    if label:
        mx, my = (p0[0] + p1[0]) / 2 + label_dx, (p0[1] + p1[1]) / 2 + label_dy
        ax.text(mx, my, label, ha="center", va="center", fontsize=label_fs,
                color=color, zorder=zorder + 1,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white",
                          edgecolor="none", alpha=0.88))


def elbow(ax, p0, p1, via="h", color=None, lw=0.9, style="-|>", zorder=8,
          ls="-"):
    """直角折线（先水平后垂直，或反之）—— 结构图里比弧线更像工程图。"""
    from matplotlib.patches import FancyArrowPatch
    color = color or S.INK
    mid = (p1[0], p0[1]) if via == "h" else (p0[0], p1[1])
    ax.plot([p0[0], mid[0]], [p0[1], mid[1]], color=color, lw=lw, ls=ls,
            zorder=zorder, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(mid, p1, arrowstyle=style, color=color,
                                 linewidth=lw, linestyle=ls, zorder=zorder,
                                 mutation_scale=9, shrinkA=0, shrinkB=1.0))


def car(ax, x, y, ang_deg=0.0, length=0.052, width=0.024, fc=None, ec=None,
        lw=0.8, zorder=6, alpha=1.0):
    """示意用的小车（axes 分数坐标，ang 为朝向，0 = 指向 +x）。"""
    from matplotlib.patches import Polygon
    fc = fc or S.OTHER_COLOR
    ec = ec or S.OTHER_EDGE
    a = math.radians(ang_deg)
    f = np.array([math.cos(a), math.sin(a)])
    l_ = np.array([-f[1], f[0]])
    c = np.array([x, y])
    hl, hw = length / 2, width / 2
    pts = [c + f * hl + l_ * hw, c + f * hl - l_ * hw,
           c - f * hl - l_ * hw, c - f * hl + l_ * hw]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec,
                         linewidth=lw, zorder=zorder, alpha=alpha))
    nose = [c + f * hl, c + f * (hl - length * 0.26) + l_ * hw * 0.6,
            c + f * (hl - length * 0.26) - l_ * hw * 0.6]
    ax.add_patch(Polygon(nose, closed=True, facecolor=ec, edgecolor="none",
                         zorder=zorder + 1, alpha=alpha))


def road(ax, x0, x1, y, lanes=3, lane_h=0.055, color="#dfe3e8",
         edge="#9aa2ac", dash_color="#ffffff", zorder=1):
    """横向直路底板 + 车道虚线。返回各车道中心线的 y。"""
    from matplotlib.patches import Rectangle
    h = lanes * lane_h
    ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, facecolor=color,
                           edgecolor="none", zorder=zorder))
    ax.plot([x0, x1], [y - h / 2, y - h / 2], color=edge, lw=1.1, zorder=zorder + 1)
    ax.plot([x0, x1], [y + h / 2, y + h / 2], color=edge, lw=1.1, zorder=zorder + 1)
    for i in range(1, lanes):
        yy = y - h / 2 + i * lane_h
        ax.plot([x0, x1], [yy, yy], color=dash_color, lw=0.9, ls=(0, (5, 5)),
                zorder=zorder + 1)
    return [y - h / 2 + (i + 0.5) * lane_h for i in range(lanes)]


def gauss_blob(ax, cx, cy, sx, sy, ang_deg=0.0, cmap=None, levels=36,
               vmax=1.0, zorder=3, alpha=1.0, extent_k=3.2):
    """二维高斯热斑（示意预测不确定性 / 风险场）。"""
    cmap = cmap or S.risk_cmap()
    a = math.radians(ang_deg)
    k = extent_k
    n = 110
    xs = np.linspace(cx - k * max(sx, sy), cx + k * max(sx, sy), n)
    ys = np.linspace(cy - k * max(sx, sy), cy + k * max(sx, sy), n)
    X, Y = np.meshgrid(xs, ys)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    Z = vmax * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
    ax.contourf(X, Y, Z, levels=levels, cmap=cmap, vmin=0, vmax=1.0,
                zorder=zorder, alpha=alpha, antialiased=True)
    return Z


def ellipse(ax, cx, cy, sx, sy, ang_deg=0.0, ec=None, fc="none", lw=0.9,
            ls="-", zorder=7, alpha=1.0):
    from matplotlib.patches import Ellipse
    ax.add_patch(Ellipse((cx, cy), 2 * sx, 2 * sy, angle=ang_deg,
                         facecolor=fc, edgecolor=ec or S.INK, linewidth=lw,
                         linestyle=ls, zorder=zorder, alpha=alpha))


def blank_axes(ax, xlim=(0, 1), ylim=(0, 1)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect("auto")
    return ax


def legend_chips(ax, items: Sequence[Tuple[str, str]], x=0.012, y=0.012,
                 dx=0.125, fontsize=6.4, zorder=12):
    """一行小色块图例（放在图底，不占坐标区）。"""
    from matplotlib.patches import Rectangle
    for i, (lab, col) in enumerate(items):
        xx = x + i * dx
        ax.add_patch(Rectangle((xx, y), 0.016, 0.014, facecolor=col,
                               edgecolor=S.GRID, linewidth=0.5, zorder=zorder))
        ax.text(xx + 0.021, y + 0.007, lab, ha="left", va="center",
                fontsize=fontsize, color=S.INK, zorder=zorder)


# ====================================================== 版面（GA2AD 式分区）

def panel(ax, x0, y0, x1, y1, tag="", title="", kind="plain", fontsize=8.4,
          tag_fontsize=12.5, zorder=2, ls="-", alpha=0.5, title_gap=0.013):
    """DRIFT Fig.1 那种带 a/b/c 角标的直角分区框。

    坐标给的是**左下/右上角**（figure 分数坐标），比 `group()` 的中心+宽高好算。
    返回 `(ix0, iy0, ix1, iy1)` —— 扣掉标题行之后的可用内区，后续内容按它排。
    """
    from matplotlib.patches import FancyBboxPatch
    fc, ec = TINT.get(kind, TINT["plain"])
    ax.add_patch(FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle="square,pad=0",
        facecolor=fc, edgecolor=ec, linewidth=1.0, linestyle=ls,
        zorder=zorder, alpha=alpha))
    ty = y1 - 0.016
    if tag:
        ax.text(x0 + 0.009, ty, tag, fontsize=tag_fontsize, fontweight="bold",
                color=S.INK, va="center", ha="left", zorder=zorder + 2)
    if title:
        ax.text(x0 + 0.009 + (0.016 if tag else 0.0), ty, title,
                fontsize=fontsize, fontweight="bold", color=S.INK,
                va="center", ha="left", zorder=zorder + 2, linespacing=1.3)
    return (x0 + 0.010, y0 + 0.010, x1 - 0.010, ty - title_gap)


def tag_only(ax, x, y, tag, title="", fontsize=8.4, tag_fontsize=12.5,
             zorder=12, gap=0.017):
    """没有分区框、只要 a/b/c 角标与小标题时用。

    `gap` 是角标与标题之间的横向间距（axes 分数坐标）。带括号的 "(a)" 比裸 "a"
    宽得多，图又越宽、同样的分数坐标对应的物理间距越小，所以这个值必须由调用方
    按图宽给，不能写死。
    """
    ax.text(x, y, tag, fontsize=tag_fontsize, fontweight="bold", color=S.INK,
            va="center", ha="left", zorder=zorder)
    if title:
        ax.text(x + gap, y, title, fontsize=fontsize, fontweight="bold",
                color=S.INK, va="center", ha="left", zorder=zorder,
                linespacing=1.3)


def flow_label(ax, x, y, text, fontsize=5.8, color=None, zorder=11,
               pad=0.18):
    """贴在连接线上的中间量标注：白底小框把线"打断"，是工程图的常规画法。"""
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            color=color or S.MUTED, zorder=zorder,
            bbox=dict(boxstyle="round,pad=%g" % pad, facecolor="white",
                      edgecolor="none", alpha=0.95))


def footnote(ax, x, y, text, fontsize=6.3, color=None, ha="center",
             va="top", zorder=10, width=None):
    """子图下方的解释小字。

    `width` 给定时按字符数自动折行 —— 中文版文案普遍比英文长 10~20%，
    手写 `\\n` 的位置在两种语言下不可能同时合适。
    """
    if width:
        import textwrap
        text = "\n".join(textwrap.wrap(text, width=width))
    return ax.text(x, y, text, ha=ha, va=va, fontsize=fontsize,
                   color=color or S.MUTED, linespacing=1.34, zorder=zorder,
                   transform=ax.transAxes if hasattr(ax, "transAxes") else None)


# ====================================================== 道路几何（等比坐标系）
# 下面这几个在 `set_aspect('equal')` 的坐标区里按**米**作图，不是分数坐标。

ROAD_FC = "#dfe3e8"
ROAD_EC = "#9aa2ac"
DASH_C = "#ffffff"


def straight_road(ax, p0, p1, width, lanes=2, zorder=1, fc=ROAD_FC,
                  dash=True, edge=True):
    """两点之间的直路段。返回车道中心线（起点, 终点）列表。"""
    from matplotlib.patches import Polygon
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    if L < 1e-9:
        return []
    t = d / L
    n = np.array([-t[1], t[0]])
    half = width / 2.0
    ax.add_patch(Polygon([p0 + n * half, p1 + n * half,
                          p1 - n * half, p0 - n * half],
                         closed=True, facecolor=fc, edgecolor="none",
                         zorder=zorder))
    if edge:
        for s in (+1, -1):
            ax.plot(*zip(p0 + n * half * s, p1 + n * half * s),
                    color=ROAD_EC, lw=1.0, zorder=zorder + 1,
                    solid_capstyle="butt")
    centres = []
    for i in range(lanes):
        off = -half + (i + 0.5) * (width / lanes)
        centres.append((p0 + n * off, p1 + n * off))
    if dash:
        for i in range(1, lanes):
            off = -half + i * (width / lanes)
            ax.plot(*zip(p0 + n * off, p1 + n * off), color=DASH_C, lw=0.9,
                    ls=(0, (6, 5)), zorder=zorder + 1)
    return centres


def roundabout(ax, c, r_out, r_in, legs=(0, 90, 180, 270), leg_w=7.0,
               leg_len=26.0, zorder=1):
    """环岛：环道圆环 + 若干进出口直路。角度单位为度，0 = +x。"""
    from matplotlib.patches import Circle, Wedge
    c = np.asarray(c, float)
    for ang in legs:
        a = math.radians(ang)
        d = np.array([math.cos(a), math.sin(a)])
        straight_road(ax, c + d * (r_in * 0.9), c + d * (r_out + leg_len),
                      leg_w, lanes=2, zorder=zorder, edge=False)
    ax.add_patch(Circle(c, r_out, facecolor=ROAD_FC, edgecolor="none",
                        zorder=zorder + 1))
    ax.add_patch(Circle(c, r_in, facecolor="#cfdcc8", edgecolor=ROAD_EC,
                        linewidth=1.0, zorder=zorder + 2))
    ax.add_patch(Circle(c, r_out, facecolor="none", edgecolor=ROAD_EC,
                        linewidth=1.0, zorder=zorder + 3))
    # 环道中心线（虚线），给轨迹示意用
    th = np.linspace(0, 2 * math.pi, 220)
    rm = 0.5 * (r_out + r_in)
    ax.plot(c[0] + rm * np.cos(th), c[1] + rm * np.sin(th), color=DASH_C,
            lw=0.9, ls=(0, (6, 5)), zorder=zorder + 3)
    return rm


def crossroads(ax, c, arm_w=7.4, arm_len=30.0, lanes=2, zorder=1,
               crosswalk=True):
    """四路交叉口：两条正交直路 + 斑马线。"""
    from matplotlib.patches import Rectangle
    c = np.asarray(c, float)
    straight_road(ax, c - np.array([arm_len, 0]), c + np.array([arm_len, 0]),
                  arm_w, lanes=lanes, zorder=zorder, edge=False)
    straight_road(ax, c - np.array([0, arm_len]), c + np.array([0, arm_len]),
                  arm_w, lanes=lanes, zorder=zorder, edge=False)
    ax.add_patch(Rectangle(c - np.array([arm_w / 2, arm_w / 2]), arm_w, arm_w,
                           facecolor=ROAD_FC, edgecolor="none",
                           zorder=zorder + 2))
    if crosswalk:
        for sx, sy, horiz in ((1, 0, False), (-1, 0, False),
                              (0, 1, True), (0, -1, True)):
            base = c + np.array([sx, sy]) * (arm_w / 2 + 1.5)
            for k in range(5):
                o = (k - 2) * (arm_w / 5.8)
                if horiz:
                    ax.add_patch(Rectangle((base[0] + o - 0.45,
                                            base[1] - 1.1), 0.9, 2.2,
                                           facecolor="white", edgecolor="none",
                                           zorder=zorder + 3, alpha=0.9))
                else:
                    ax.add_patch(Rectangle((base[0] - 1.1,
                                            base[1] + o - 0.45), 2.2, 0.9,
                                           facecolor="white", edgecolor="none",
                                           zorder=zorder + 3, alpha=0.9))


def vehicle(ax, x, y, yaw_deg=0.0, length=4.6, width=1.9, fc=None, ec=None,
            lw=0.8, zorder=8, alpha=1.0, label=None, label_fs=6.0):
    """等比坐标系里按米画的车（yaw: 0 = +x）。"""
    from matplotlib.patches import Polygon
    fc = fc or S.OTHER_COLOR
    ec = ec or S.OTHER_EDGE
    a = math.radians(yaw_deg)
    f = np.array([math.cos(a), math.sin(a)])
    l_ = np.array([-f[1], f[0]])
    c = np.array([float(x), float(y)])
    hl, hw = length / 2.0, width / 2.0
    ax.add_patch(Polygon([c + f * hl + l_ * hw, c + f * hl - l_ * hw,
                          c - f * hl - l_ * hw, c - f * hl + l_ * hw],
                         closed=True, facecolor=fc, edgecolor=ec, linewidth=lw,
                         zorder=zorder, alpha=alpha))
    ax.add_patch(Polygon([c + f * hl,
                          c + f * (hl - length * 0.22) + l_ * hw * 0.62,
                          c + f * (hl - length * 0.22) - l_ * hw * 0.62],
                         closed=True, facecolor=ec, edgecolor="none",
                         zorder=zorder + 1, alpha=alpha))
    if label:
        ax.text(c[0], c[1] - hw - 1.4, label, ha="center", va="top",
                fontsize=label_fs, color=S.INK, zorder=zorder + 2)
    return c


def cyclist(ax, x, y, yaw_deg=0.0, fc=None, zorder=8):
    """VRU 示意（比车小、换个颜色就够，不必画人形）。"""
    from matplotlib.patches import Circle, Polygon
    fc = fc or S.VRU_COLOR
    a = math.radians(yaw_deg)
    f = np.array([math.cos(a), math.sin(a)])
    c = np.array([float(x), float(y)])
    ax.add_patch(Polygon([c + f * 0.9, c + f * 0.9 - np.array([-f[1], f[0]]) * 0.0,
                          c - f * 0.9], closed=False, facecolor="none",
                         edgecolor=fc, linewidth=2.2, zorder=zorder))
    ax.add_patch(Circle(c + f * 0.55, 0.42, facecolor=fc, edgecolor="#8c3f28",
                        linewidth=0.6, zorder=zorder + 1))


def conflict_mark(ax, x, y, size=1.8, color="#d7263d", zorder=14, lw=0.7):
    """冲突点星爆标记（RiskNet Fig.4 用的那种）。"""
    from matplotlib.patches import Polygon
    pts = []
    for i in range(16):
        a = math.pi * i / 8.0 - math.pi / 2
        r = size if i % 2 == 0 else size * 0.44
        pts.append((x + r * math.cos(a), y + r * math.sin(a)))
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="white",
                         linewidth=lw, zorder=zorder))


def cone(ax, apex, target, half_deg, length, color="#2b3138", alpha=0.16,
         zorder=4):
    """视野/盲区扇形（等比坐标系，米）。"""
    from matplotlib.patches import Polygon
    apex = np.asarray(apex, float)
    d = np.asarray(target, float) - apex
    a0 = math.atan2(d[1], d[0])
    th = np.linspace(a0 - math.radians(half_deg), a0 + math.radians(half_deg), 24)
    pts = [apex] + [apex + length * np.array([math.cos(t), math.sin(t)])
                    for t in th]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, alpha=alpha,
                         edgecolor="none", zorder=zorder))


def cov_chain(ax, pts, sig, ang_deg=None, color=None, alpha=0.16, lw=0.8,
              zorder=7, every=1, fill=True):
    """沿一条轨迹画逐步协方差椭圆链（预测不确定性随时域增长）。

    `sig` 可以是标量或与 `pts` 等长的序列（逐步 σ）；短轴固定取长轴的 0.55，
    这是 LevelX 上实测的纵/横各向异性量级。
    """
    from matplotlib.patches import Ellipse
    color = color or S.ACCENT
    pts = np.asarray(pts, float)
    n = len(pts)
    sig = np.full(n, float(sig)) if np.isscalar(sig) else np.asarray(sig, float)
    for i in range(0, n, max(1, int(every))):
        if ang_deg is None:
            j = min(i + 1, n - 1)
            d = pts[j] - pts[max(0, i - 1)]
            a = math.degrees(math.atan2(d[1], d[0])) if np.linalg.norm(d) > 1e-9 else 0.0
        else:
            a = ang_deg
        ax.add_patch(Ellipse(pts[i], 2 * sig[i], 2 * sig[i] * 0.55, angle=a,
                             facecolor=color if fill else "none", alpha=alpha,
                             edgecolor=color, linewidth=lw, zorder=zorder))
