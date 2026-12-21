"""论文配图统一视觉风格（配色、字体、相态色表、绘制基元）。

目标：所有图共用一套克制的学术配色与字号，避免"每张图一个样"的拼凑感；
同时避免默认 matplotlib 配色（tab10）带来的"模板味"。
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------- 配色

# 主色板：低饱和、印刷友好，灰阶下仍可区分
INK = "#1b1f23"          # 正文/边框
MUTED = "#6b7280"        # 次要文字
GRID = "#e0e2e3"

ACCENT = "#305d80"       # 主强调（深蓝）
ACCENT2 = "#b45332"      # 次强调（砖红）
ACCENT3 = "#2e7d5b"      # 第三强调（墨绿）
ACCENT4 = "#8a6d3b"      # 第四强调（赭）

SERIES = (ACCENT, ACCENT2, ACCENT3, ACCENT4, "#6a4c93", "#0f766e", "#9d174d")

# 四级相态配色（从安全到危险，色相连续、明度递减）
PHASE_COLORS = {
    "safe": "#3f7f6f",
    "warning": "#d9a441",
    "danger": "#c4622d",
    "occurrence": "#9b2226",
}
# 严重度递增：安全 ≺ 预警 ≺ 危险 ≺ 不可规避
PHASE_ORDER = ("safe", "warning", "danger", "occurrence")
PHASE_LABEL = {"safe": "Safe", "warning": "Warning",
               "danger": "Critical", "occurrence": "Unavoidable"}

EGO_COLOR = "#ffd166"
EGO_EDGE = "#7a4b00"
OTHER_COLOR = "#7fb3d5"
OTHER_EDGE = "#1b3b55"
VRU_COLOR = "#e07a5f"


def risk_cmap():
    """风险场热力色标：透明 → 蓝 → 青 → 黄 → 红，低值完全透明以露出底图。

    不用 matplotlib 的 `jet`：jet 的亮度不单调，印刷与灰度复印下会误导读数。
    这里的色标亮度单调上升，且低端 alpha 渐变到 0，叠在正射底图上不糊路面。
    """
    from matplotlib.colors import LinearSegmentedColormap
    stops = [
        (0.00, (0.11, 0.17, 0.42, 0.00)),
        (0.12, (0.13, 0.28, 0.60, 0.28)),
        (0.32, (0.10, 0.52, 0.72, 0.58)),
        (0.52, (0.20, 0.72, 0.60, 0.74)),
        (0.70, (0.86, 0.78, 0.25, 0.85)),
        (0.86, (0.90, 0.47, 0.15, 0.92)),
        (1.00, (0.69, 0.08, 0.13, 0.97)),
    ]
    return LinearSegmentedColormap.from_list(
        "avf_risk", [(p, c) for p, c in stops])


def apply(lang: str = "en") -> None:
    """设定全局 rcParams。lang='zh' 时切到中文字体。"""
    import matplotlib as mpl
    import os as _os
    _first = _os.environ.get("AVF_FONT", "SimSun")
    fam = ([_first, "Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
           if lang == "zh" else ["DejaVu Sans"])
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": fam,
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": GRID,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "standard",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ---------------------------------------------------------------- 绘制基元

def obb(ax, x: float, z: float, yaw: float, length: float, width: float,
        facecolor: str, edgecolor: str, lw: float = 0.9, zorder: int = 6,
        alpha: float = 1.0):
    """按车体朝向画一个有向包围盒（yaw 定义：0 指向 +z，顺时针为正）。"""
    from matplotlib.patches import Polygon
    fwd = np.array([math.sin(yaw), math.cos(yaw)])
    lft = np.array([-fwd[1], fwd[0]])
    c = np.array([x, z])
    hl, hw = length / 2.0, width / 2.0
    pts = [c + fwd * hl + lft * hw, c + fwd * hl - lft * hw,
           c - fwd * hl - lft * hw, c - fwd * hl + lft * hw]
    p = Polygon(pts, closed=True, facecolor=facecolor, edgecolor=edgecolor,
                linewidth=lw, zorder=zorder, alpha=alpha)
    ax.add_patch(p)
    # 车头小三角，便于一眼看出朝向
    nose = [c + fwd * hl, c + fwd * (hl - min(1.1, length * 0.26)) + lft * hw * 0.62,
            c + fwd * (hl - min(1.1, length * 0.26)) - lft * hw * 0.62]
    ax.add_patch(Polygon(nose, closed=True, facecolor=edgecolor, edgecolor="none",
                         zorder=zorder + 1, alpha=min(1.0, alpha + 0.1)))
    return p


def halo(lw: float = 1.3, fg: str = "#10151c"):
    """给浅色文字加深色描边，压在热力图上仍然看得清。"""
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=lw, foreground=fg)]


def callout(ax, xy_text, xy_point, text: str, color: str = INK,
            fontsize: float = 6.4, zorder: int = 20, ha: str = "left",
            va: str = "center", leader: str = "white"):
    """RiskNet 风格的引线文字框。

    `xy_text` 用 **axes 分数坐标**（0–1），`xy_point` 用数据坐标 —— 这样换取景框时
    文字框始终贴在画面四角，不会被挤到画布外。
    """
    ax.annotate(
        text, xy=xy_point, xycoords="data", xytext=xy_text,
        textcoords="axes fraction", ha=ha, va=va,
        fontsize=fontsize, color=color, zorder=zorder, linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", alpha=0.90,
                  edgecolor=GRID, linewidth=0.5),
        annotation_clip=False,
        arrowprops=dict(arrowstyle="-", color=leader, linewidth=0.8,
                        alpha=0.95, shrinkA=1.0, shrinkB=2.5,
                        connectionstyle="arc3,rad=0.0"))


def panel_tag(ax, tag: str, dx: float = -0.085, dy: float = 1.045):
    """子图编号 (a)(b)(c)。"""
    ax.text(dx, dy, tag, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="top", ha="left", color=INK)


def tidy(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, alpha=0.55, linewidth=0.55)
        ax.set_axisbelow(True)


def phase_strip(ax, t: Sequence[float], phases: Sequence[str],
                y0: float = 0.0, h: float = 0.055):
    """在风险曲线下方画一条相态色带。"""
    from matplotlib.patches import Rectangle
    if len(t) < 2:
        return
    for i in range(len(t)):
        a = t[i] if i == 0 else 0.5 * (t[i - 1] + t[i])
        b = t[i] if i == len(t) - 1 else 0.5 * (t[i] + t[i + 1])
        r = Rectangle((a, y0), max(b - a, 1e-6), h,
                      facecolor=PHASE_COLORS.get(phases[i], MUTED),
                      edgecolor="none", zorder=4,
                      transform=ax.get_xaxis_transform())
        r.set_clip_on(False)
        ax.add_patch(r)
