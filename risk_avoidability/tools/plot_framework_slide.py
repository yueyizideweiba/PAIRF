#!/usr/bin/env python
"""给 PPT 用的框架图（大字号版）：只画六阶段闭环 + 知识图谱支路。

刊印版 `fig_framework_v2` 是 7.8 in 宽的四分区图，塞进 5.3 in 的版面后字高只剩
4–5 pt，投影上不可读。这里按 12.4 in × 4.0 in 重排：上两行六个阶段，第三行一条
知识图谱支路，字号按版面真实给（标题 11 pt、正文 8.5 pt），不依赖缩放。

产物：runs/figs/fig_framework_slide_{zh,en}.{png,pdf}

用法：
    python tools/plot_framework_slide.py --lang both
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from experiments.viz import style as S, i18n  # noqa: E402
from experiments.viz.i18n import T  # noqa: E402

W_IN, H_IN = 12.4, 3.35

FILL = {
    "input": "#f2f5f8", "predict": "#eff5f1", "solve": "#fbf3ea",
    "repr": "#f3f1f8", "decide": "#fbefef", "kg": "#f7f4ea",
}
EDGE = {
    "input": "#7d97ad", "predict": "#71967f", "solve": "#b98b62",
    "repr": "#8c7ea8", "decide": "#b07d84", "kg": "#a89566",
}

FS_TITLE = 11.0
FS_BODY = 8.6
FS_LABEL = 8.4


def box(ax, x, y, w, h, title, lines, kind, fs_title=FS_TITLE, fs_body=FS_BODY):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h,
                           facecolor=FILL[kind], edgecolor=EDGE[kind],
                           linewidth=1.0, zorder=3))
    ax.text(x, y + h * 0.24, title, ha="center", va="center",
            fontsize=fs_title, color=S.INK, zorder=4)
    ax.text(x, y - h * 0.12, "\n".join(lines), ha="center", va="center",
            fontsize=fs_body, color="#333a42", zorder=4, linespacing=1.45)


def arrow(ax, p, q, label=None, color=S.INK, ls="-", lw=1.0, lx=0.0, ly=0.0):
    ax.annotate("", xy=q, xytext=p,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                ls=ls, mutation_scale=11, shrinkA=0, shrinkB=0),
                zorder=5)
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label,
                ha="center", va="center", fontsize=FS_LABEL, color="#3d444b",
                zorder=6,
                bbox=dict(boxstyle="square,pad=0.15", facecolor="white",
                          edgecolor="none"))


def build(lang, outdir):
    S.apply(lang)
    i18n.set_lang(lang)
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    xs = [0.175, 0.500, 0.825]
    BW, BH = 0.250, 0.215
    y1, y2 = 0.870, 0.590          # 两行中心

    b1 = (xs[0], y1)
    b2 = (xs[1], y1)
    b3 = (xs[2], y1)
    b4 = (xs[2], y2)
    b5 = (xs[1], y2)
    b6 = (xs[0], y2)

    box(ax, *b1, BW, BH, T("① Scene input", "① 多源场景输入"),
        [T("LevelX tracks · lanelet map", "LevelX 轨迹 · lanelet 地图"),
         T("ego state · visibility set", "主车状态 · 可见性集合")], "input")
    box(ax, *b2, BW, BH, T("② Multi-modal prediction (QTP)", "② 多模态轨迹预测（QTP）"),
        [T("dilated TCN + cross-attention", "膨胀 TCN + 交叉注意力"),
         T("$K$ modes $(\\mu_k,\\Sigma_k,\\pi_k)$ + $p_u$",
           "$K$ 模态 $(\\mu_k,\\Sigma_k,\\pi_k)$ + $p_u$")], "predict")
    box(ax, *b3, BW, BH, T("③ Conformal calibration", "③ 共形预测区域校准"),
        [T("split conformal, coverage $\\geq 1-\\alpha$", "分裂共形，覆盖率 $\\geq 1-\\alpha$"),
         T("radius $\\hat q_t\\rightarrow$ $\\Sigma^{\\rm cal}$", "半径 $\\hat q_t\\rightarrow$ $\\Sigma^{\\rm cal}$")],
        "predict")
    box(ax, *b4, BW, BH, T("④ Avoidability solving", "④ 可规避性求解"),
        [T("$\\mathcal{U}_c\\subseteq\\mathcal{U}_e$; for each $u$: $P_{\\rm hit}(u)$",
           "$\\mathcal{U}_c\\subseteq\\mathcal{U}_e$；逐个 $u$ 求 $P_{\\rm hit}(u)$"),
         T("two levels $A_c$, $A_e$", "两个可保证水平 $A_c$、$A_e$")], "solve")
    box(ax, *b5, BW, BH, T("⑤ Spatio-temporal risk", "⑤ 风险的时空表征"),
        [T("guaranteed field $A(x)$ · worst slice", "可保证场 $A(x)$ · 最坏切片"),
         T("LRP · TAI · danger envelope", "最晚响应点 · 时间可规避指数")], "repr")
    box(ax, *b6, BW, BH, T("⑥ Decision & verification", "⑥ 决策与可执行验证"),
        [T("phase $\\rightarrow$ action cascade · MPC", "相态 $\\rightarrow$ 动作级联 · MPC"),
         T("executable-LRP probe · write-back", "可执行 LRP 探针 · 状态回写")], "decide")

    half = BW / 2
    arrow(ax, (b1[0] + half, y1), (b2[0] - half, y1),
          T("tracks + map", "轨迹 + 地图"), ly=0.028)
    arrow(ax, (b2[0] + half, y1), (b3[0] - half, y1),
          T("modes + $p_u$", "模态 + $p_u$"), ly=0.028)
    arrow(ax, (b3[0], y1 - BH / 2), (b4[0], y2 + BH / 2),
          T("$\\Sigma^{\\rm cal}$", "$\\Sigma^{\\rm cal}$"), lx=0.062)
    arrow(ax, (b4[0] - half, y2), (b5[0] + half, y2),
          T("$A_c$, $A_e$, $P_{\\rm hit0}$", "$A_c$、$A_e$、$P_{\\rm hit0}$"), ly=0.028)
    arrow(ax, (b5[0] - half, y2), (b6[0] + half, y2),
          T("$t_{\\rm LRP}$, phase", "$t_{\\rm LRP}$、相态"), ly=0.028)

    # 闭环：左侧留白处回到 ①
    xb = 0.021
    yb = 0.725
    ax.plot([b6[0] - half, xb, xb, b1[0] - half],
            [y2, y2, y1, y1], color=S.INK, lw=1.0, zorder=2,
            solid_capstyle="butt")
    ax.annotate("", xy=(b1[0] - half, y1), xytext=(xb + 0.0001, y1),
                arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=1.0,
                                mutation_scale=11), zorder=5)
    ax.text(0.030, 0.418,
            T("closed loop: control $(a,\\delta)$ $\\rightarrow$ next frame",
              "闭环：控制量 $(a,\\delta)$ $\\rightarrow$ 下一帧"),
            ha="left", va="center", fontsize=FS_LABEL, color="#3d444b", zorder=6)

    # 知识图谱：两条独立通道，分左右两半画，避免把"只调预算"的旧说法继续带下去
    ky0, ky1 = 0.025, 0.305
    kx0, kx1 = 0.021, 0.979
    kxm = (kx0 + kx1) / 2 - 0.006
    ax.add_patch(Rectangle((kx0, ky0), kxm - kx0, ky1 - ky0,
                           facecolor=FILL["kg"], edgecolor=EDGE["kg"],
                           linewidth=0.9, linestyle=(0, (4, 3)), zorder=1))
    ax.add_patch(Rectangle((kxm + 0.012, ky0), kx1 - kxm - 0.012, ky1 - ky0,
                           facecolor="#f6f0ea", edgecolor=S.ACCENT2,
                           linewidth=0.9, linestyle=(0, (4, 3)), zorder=1))
    ax.text(kx0 + 0.012, ky1 - 0.040,
            T("Budget channel: snapshots $\\rightarrow$ typed events $\\rightarrow$ "
              "$\\varepsilon_{\\rm eff}(t)$  (only topology/relation fire this round)",
              "预算通道：快照差分 $\\rightarrow$ 带类型事件 $\\rightarrow$ "
              "风险预算 $\\varepsilon_{\\rm eff}(t)$（本轮仅拓扑/关系族触发）"),
            ha="left", va="center", fontsize=FS_LABEL + 0.2, color="#5a4f31")
    ax.text(kxm + 0.024, ky1 - 0.040,
            T("Boundary channel (new): semantic edges $\\rightarrow$ lane-aware gap "
              "vs. $d_{\\rm LRP}$ $\\rightarrow$ veto \"safe\"",
              "边界通道（新增）：语义边 $\\rightarrow$ 车道感知面间距 vs. $d_{\\rm LRP}$ "
              "$\\rightarrow$ 否决\"安全\""),
            ha="left", va="center", fontsize=FS_LABEL + 0.2, color=S.ACCENT2,
            fontweight="bold")

    # 左半：四个快照 + 事件族
    base = [(0.0, 0.0), (-0.30, -0.55), (0.30, -0.60), (0.0, -1.05)]
    cy = ky0 + 0.075
    scale = 0.027
    for i in range(4):
        cx = kx0 + 0.050 + i * 0.050
        ax.add_patch(Rectangle((cx - 0.022, cy - 0.046), 0.044, 0.092,
                               facecolor="white", edgecolor="#cdd3da",
                               linewidth=0.6, zorder=3))
        pos = [(cx + p[0] * scale, cy + p[1] * scale) for p in base]
        edges = [(0, 1), (0, 2), (1, 3), (2, 3)] + ([(0, 3)] if i >= 1 else [])
        for (p, q) in edges:
            hot = (p, q) == (0, 3) and i >= 2
            ax.plot([pos[p][0], pos[q][0]], [pos[p][1], pos[q][1]],
                    color=S.ACCENT2 if hot else "#b6ab8c",
                    lw=1.2 if hot else 0.6, zorder=4)
        for j, p in enumerate(pos):
            ax.add_patch(Circle(p, 0.0050,
                                facecolor=S.EGO_COLOR if j == 0 else "#e8ebee",
                                edgecolor="#6d747c", linewidth=0.5, zorder=5))
    ax.text(kx0 + 0.252, cy + 0.030,
            T("topology/relation fire $\\cdot$ occlusion off $\\cdot$ "
              "metric not fired",
              "拓扑/关系已触发 $\\cdot$ 遮挡关闭 $\\cdot$ 度量未触发"),
            ha="left", va="center", fontsize=FS_LABEL - 0.6, color="#333a42")
    ax.text(kx0 + 0.252, cy - 0.034,
            T("tighten 0.4 s / relax 2.5 s, floor 0.01",
              "收紧 0.4 s / 放松 2.5 s，下界 0.01"),
            ha="left", va="center", fontsize=FS_LABEL - 0.6, color="#333a42")

    # 右半：车道感知面间距 vs d_LRP（迷你曲线）
    axb = fig.add_axes([kxm + 0.028, ky0 + 0.028, 0.150, ky1 - ky0 - 0.090])
    import numpy as _np
    tt = _np.linspace(0, 3, 150)
    gap_m = 9.0 - 2.9 * tt
    d_lrp = 0.4 + 0.55 * tt + 1.1 * _np.clip(tt - 1.0, 0, None) ** 2 * 0.4
    axb.plot(tt, gap_m, color=S.ACCENT, lw=1.3)
    axb.plot(tt, d_lrp, color=S.ACCENT2, lw=1.1, ls=(0, (3, 2)))
    cross = int(_np.argmax(gap_m <= d_lrp))
    if gap_m[cross] <= d_lrp[cross]:
        axb.axvspan(tt[cross], 3.0, color=S.PHASE_COLORS["danger"], alpha=0.20, lw=0)
    axb.set_xlim(0, 3)
    axb.set_ylim(0, 10)
    axb.set_xticks([])
    axb.set_yticks([])
    for sp in axb.spines.values():
        sp.set_color(S.GRID)
    ax.text(kxm + 0.188, ky0 + 0.145,
            T("same-lane\nclosing",
              "同车道\n接近中"),
            ha="left", va="center", fontsize=FS_LABEL - 1.0, color=S.ACCENT,
            linespacing=1.2)
    ax.text(kxm + 0.188, ky0 + 0.060,
            T("adjacent lane\n$\\Rightarrow$ gap $=\\infty$",
              "邻道\n$\\Rightarrow$ 面间距 $=\\infty$"),
            ha="left", va="center", fontsize=FS_LABEL - 1.0, color=S.MUTED,
            linespacing=1.2)

    # 预算通道箭头：从左半升到 ④（只改 ε）
    ax.annotate("", xy=(b4[0] - 0.02, y2 - BH / 2), xytext=(b4[0] - 0.02, ky1),
                arrowprops=dict(arrowstyle="-|>", color=S.ACCENT4, lw=1.1,
                                ls=(0, (4, 3)), mutation_scale=11), zorder=6)
    ax.text(b4[0] + 0.012, (y2 - BH / 2 + ky1) / 2 + 0.014,
            T("$\\varepsilon_{\\rm eff}(t)$", "$\\varepsilon_{\\rm eff}(t)$"),
            ha="left", va="center", fontsize=FS_LABEL + 0.2, color=S.ACCENT4)
    # 边界通道箭头：从右半升到 ⑥（直接否决 safe，不经过 ε）
    ax.annotate("", xy=(b6[0] + 0.02, y2 - BH / 2), xytext=(kxm + 0.300, ky1),
                arrowprops=dict(arrowstyle="-|>", color=S.ACCENT2, lw=1.1,
                                ls=(0, (4, 3)), mutation_scale=11,
                                connectionstyle="arc3,rad=0.12"), zorder=6)
    ax.text(b6[0] + 0.045, (y2 - BH / 2 + ky1) / 2 - 0.004,
            T("veto \"safe\"", "否决\"安全\""),
            ha="left", va="center", fontsize=FS_LABEL, color=S.ACCENT2,
            fontweight="bold")

    os.makedirs(outdir, exist_ok=True)
    base_path = os.path.join(outdir, "fig_framework_slide_%s" % lang)
    fig.savefig(base_path + ".png", dpi=300, facecolor="white")
    fig.savefig(base_path + ".pdf", facecolor="white")
    plt.close(fig)
    print("→", base_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="both", choices=("en", "zh", "both"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "runs", "figs"))
    a = ap.parse_args()
    for lang in (["en", "zh"] if a.lang == "both" else [a.lang]):
        build(lang, a.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
