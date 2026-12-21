#!/usr/bin/env python
"""第二类论文配图：消融、方法对比、共形校准、风险场对照、跨数据集全景。

这一组图刻意**不模仿** RiskNet 的版式，而是围绕本方法自己的四个组件
（QTP 预测器 / 解析接触概率 / 共形区域校准 / 可达集未知风险）组织论证：
每张图回答一个审稿人一定会问的问题。

所有数值直接来自 runs/ 下的真实实验产物，脚本内不硬编码任何结果。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from experiments.viz import style as S, i18n  # noqa: E402
from experiments.viz.i18n import T  # noqa: E402

DS_ORDER = ("highD", "inD", "rounD", "exiD")
DT = 0.2


def save(fig, outdir: str, name: str, fmts=("png", "pdf")):
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, name + i18n.suffix())
    for f in fmts:
        fig.savefig("%s.%s" % (base, f), dpi=330 if f == "png" else None)
    plt.close(fig)
    print("→", base)
    return base


def _short(name: str) -> str:
    """变体名缩短成两行，避免 x 轴标签互相叠压（并按语言翻译）。

    键名来自 ablation.json，是实验产物里的英文原名，不能改；只在**显示层**翻译。
    """
    table = {
        "Full (ours)": T("Full\n(ours)", "完整\n（本文）"),
        "Full − boundary gate": T("w/o boundary\ngate (KG)", "去边界\n门控（KG）"),
        "w/o QTP (CV pred.)": T("w/o QTP\n(CV pred.)", "去 QTP\n（CV 预测）"),
        "w/o conformal": T("w/o\nconformal", "去共形\n校准"),
        "w/o analytic (MC)": T("w/o analytic\n(MC sampling)",
                               "去解析积分\n（MC 采样）"),
        "w/o reachability r_u": T("w/o reach.\n$r_u$", "去可达集\n$r_u$"),
    }
    return table.get(name, name)


# ================================================================ 图 1：消融

def fig_ablation(abl: dict, outdir: str):
    names = list(abl)
    full = "Full (ours)"
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.95))

    # (a) 四级相态分布 —— 看的是"分级有没有判别力"
    ax = axes[0]
    bottom = np.zeros(len(names))
    for ph in S.PHASE_ORDER:
        v = np.array([abl[k]["phases"].get(ph, 0) for k in names], dtype=float)
        ax.bar(range(len(names)), v, bottom=bottom, width=0.66,
               color=S.PHASE_COLORS[ph], edgecolor="white", linewidth=0.6,
               label=i18n.phase(ph))
        for i, (b, h) in enumerate(zip(bottom, v)):
            if h >= 4:
                ax.text(i, b + h / 2, "%d" % h, ha="center", va="center",
                        fontsize=6.4, color="white", fontweight="bold")
        bottom += v
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([_short(k) for k in names], fontsize=6.8)
    ax.set_ylabel(T("Number of frames ($n$=%d)", "帧数 ($n$=%d)") % abl[full]["n"])
    ax.set_title(T("(a) Phase distribution across variants", "(a) 各变体的相态分布"), fontsize=9)
    ax.legend(loc="upper right", ncol=2, fontsize=6.4, handlelength=1.1,
              columnspacing=0.7, borderpad=0.3)
    S.tidy(ax)

    # (b) 漏危率与误报率 —— 换成全帧消融后，判别力直接看这两项
    ax = axes[1]
    has_miss = all("miss" in abl[n] and abl[n]["miss"] is not None for n in names)
    if has_miss:
        keys = [("miss", T("miss", "漏危"), S.PHASE_COLORS["danger"]),
                ("fa", T("false alarm", "误报"), S.MUTED)]
        w = 0.34
        xs = np.arange(len(names))
        for i, (k, lab, col) in enumerate(keys):
            v = [abl[n][k] for n in names]
            b = ax.bar(xs + (i - 0.5) * w, v, width=w, color=col, label=lab,
                       edgecolor="white", linewidth=0.5)
            ax.bar_label(b, fmt="%.1f", fontsize=5.6, padding=1.2)
        ax.set_xticks(xs)
        ax.set_xticklabels([_short(k) for k in names], fontsize=6.8)
        ax.set_ylabel(T("Rate (%)", "比率 (%)"))
        ax.set_ylim(0, 100)
        ax.set_title(T("(b) Miss rate and false-alarm rate", "(b) 漏危率与误报率"),
                     fontsize=9)
        ax.legend(loc="upper center", ncol=2, fontsize=6.6, handlelength=1.1,
                  columnspacing=0.8, borderpad=0.3)
    else:
        keys = [("mean_p_hit0", "$\\bar{P}_{\\mathrm{hit}}$", S.ACCENT),
                ("mean_a_e", "$\\bar{A}_e$", S.ACCENT3),
                ("phase_entropy", T("Phase entropy", "相态熵"), S.ACCENT4)]
        w = 0.26
        xs = np.arange(len(names))
        for i, (k, lab, col) in enumerate(keys):
            v = [abl[n][k] for n in names]
            b = ax.bar(xs + (i - 1) * w, v, width=w, color=col, label=lab,
                       edgecolor="white", linewidth=0.5)
            ax.bar_label(b, fmt="%.2f", fontsize=5.6, padding=1.2)
        ax.set_xticks(xs)
        ax.set_xticklabels([_short(k) for k in names], fontsize=6.8)
        ax.set_ylim(0, 1.06)
        ax.set_title(T("(b) Scalar risk metrics", "(b) 标量风险指标"), fontsize=9)
        ax.legend(loc="upper center", ncol=3, fontsize=6.6, handlelength=1.1,
                  columnspacing=0.8, borderpad=0.3)
    S.tidy(ax)

    # (c) 跨种子标准差 —— 解析估计量的核心卖点（可复现性）
    ax = axes[2]
    v = np.array([abl[n]["seed_std"] for n in names])
    cols = [S.ACCENT2 if x > 1e-9 else S.ACCENT for x in v]
    b = ax.bar(xs, v, width=0.6, color=cols, edgecolor="white", linewidth=0.6)
    ax.bar_label(b, labels=["%.4f" % x if x > 0 else "0 (exact)" for x in v],
                 fontsize=6.4, padding=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([_short(k) for k in names], fontsize=6.8)
    ax.set_ylabel(T("Std. of $P_{\\mathrm{hit}}$ across 5 seeds", "5 个随机种子下 $P_{\\mathrm{hit}}$ 的标准差"))
    ax.set_ylim(0, max(v.max() * 1.42, 1e-3))
    ax.set_title(T("(c) Run-to-run reproducibility", "(c) 多次运行的可复现性"), fontsize=9)
    ax.legend(handles=[Patch(facecolor=S.ACCENT, label=T("Closed-form estimator", "闭式估计器")),
                       Patch(facecolor=S.ACCENT2, label=T("Monte-Carlo estimator", "蒙特卡洛估计器"))],
              loc="upper left", fontsize=6.6, handlelength=1.1, borderpad=0.3)
    S.tidy(ax)

    # 边界门控一行：如实标注漏危与误报两侧的数字，并指向图 4-13 的判决曲线
    if has_miss and "Full − boundary gate" in abl:
        m_full, m_gate = abl[full]["miss"], abl["Full − boundary gate"]["miss"]
        f_full, f_gate = abl[full]["fa"], abl["Full − boundary gate"]["fa"]
        note = T(
            "Note: the boundary gate (KG) halves the miss rate (%.1f%% -> %.1f%%) "
            "while the false-alarm rate moves from %.1f%% to %.1f%%; at an equal "
            "false-alarm budget its recall is higher (Fig. 4-13).",
            "注：边界门控（知识图谱）把漏危率减半（%.1f%% → %.1f%%），误报率由 "
            "%.1f%% 变为 %.1f%%；在相同误报预算下召回更高（见图 4-13）。"
        ) % (m_gate, m_full, f_gate, f_full)
    else:
        note = ""
    fig.text(0.5, 0.012, note, ha="center", va="bottom", fontsize=7.0,
             color=S.MUTED, style="italic")
    fig.suptitle(T("Component-wise ablation of the proposed framework "
                   "(12 cases × 125 frames, %d samples)",
                   "所提框架的逐组件消融（12 案例 × 125 帧，样本量 %d）") % abl[full]["n"],
                 fontsize=11, y=0.985)
    fig.subplots_adjust(left=0.055, right=0.988, top=0.855, bottom=0.215,
                        wspace=0.235)
    return save(fig, outdir, "fig_ablation")


# ========================================================= 图 2：预测器对比

def fig_prediction(pc: dict, outdir: str):
    dss = [d for d in DS_ORDER if d in pc]
    methods = ["QTP", "CV", "CA"]
    cols = {"QTP": S.ACCENT, "CV": S.ACCENT2, "CA": S.ACCENT4}
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.85))

    for ax, key, lab, tag in ((axes[0], "minADE", "minADE (m)", "(a)"),
                              (axes[1], "minFDE", "minFDE (m)", "(b)")):
        xs = np.arange(len(dss))
        w = 0.26
        for i, m in enumerate(methods):
            v = [pc[d][m][key] for d in dss]
            b = ax.bar(xs + (i - 1) * w, v, width=w, color=cols[m], label=m,
                       edgecolor="white", linewidth=0.5,
                       zorder=5 if m == "QTP" else 4)
            ax.bar_label(b, fmt="%.2f", fontsize=5.8, padding=1.2)
        ax.set_xticks(xs)
        ax.set_xticklabels(dss)
        ax.set_ylabel(lab)
        ax.set_title("%s 3 s %s on held-out recordings" % (tag, key), fontsize=9)
        ax.legend(loc="upper left", fontsize=7, handlelength=1.1, borderpad=0.3)
        S.tidy(ax)

    # (c) QTP 相对 CV 的相对提升 —— 直接回答"换掉 RiskNet 血统值不值"
    ax = axes[2]
    imp_a = [100.0 * (1 - pc[d]["QTP"]["minADE"] / pc[d]["CV"]["minADE"]) for d in dss]
    imp_f = [100.0 * (1 - pc[d]["QTP"]["minFDE"] / pc[d]["CV"]["minFDE"]) for d in dss]
    ys = np.arange(len(dss))
    h = 0.34
    b1 = ax.barh(ys + h / 2, imp_a, height=h, color=S.ACCENT, label="minADE")
    b2 = ax.barh(ys - h / 2, imp_f, height=h, color=S.ACCENT3, label="minFDE")
    for b in (b1, b2):
        ax.bar_label(b, fmt="%.1f%%", fontsize=6.4, padding=2)
    ax.axvline(np.mean(imp_a + imp_f), color=S.ACCENT2, ls="--", lw=1.0,
               zorder=6, label="mean = %.1f%%" % np.mean(imp_a + imp_f))
    ax.set_yticks(ys)
    ax.set_yticklabels(dss)
    ax.set_xlabel(T("Error reduction of QTP w.r.t. the CV baseline (%)", "QTP 相对 CV 基线的误差下降 (%)"))
    ax.set_xlim(0, max(imp_a + imp_f) * 1.30)
    ax.set_title(T("(c) Relative improvement over CV", "(c) 相对 CV 基线的改进幅度"), fontsize=9)
    ax.legend(loc="lower right", fontsize=7, handlelength=1.1, borderpad=0.3)
    S.tidy(ax, grid_axis="x")

    n_tot = sum(int(pc[d].get("_n", 0)) for d in dss)
    fig.suptitle(T("Trajectory prediction accuracy: quantile trajectory "
                   "predictor (QTP) vs. constant-velocity / "
                   "constant-acceleration baselines (%d windows)",
                   "轨迹预测精度：分位数轨迹预测器（QTP）与匀速 / 匀加速基线的"
                   "对比（%d 个窗口）") % n_tot, fontsize=10.5, y=0.985)
    fig.subplots_adjust(left=0.052, right=0.988, top=0.845, bottom=0.115,
                        wspace=0.235)
    return save(fig, outdir, "fig_prediction_compare")


# ========================================================= 图 3：共形校准

def fig_conformal(cf: dict, outdir: str):
    groups = cf["groups"]
    dss = [d for d in DS_ORDER if d in groups]
    alpha = float(cf["alpha"])
    scale = float(np.sqrt(-2.0 * np.log(alpha)))
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.85))

    # (a) 逐步覆盖半径
    ax = axes[0]
    for i, d in enumerate(dss):
        q = np.asarray(groups[d]["q"], dtype=float)
        t = (np.arange(len(q)) + 1) * DT
        ax.plot(t, q, marker="o", ms=3.2, lw=1.5, color=S.SERIES[i], label=d)
    ax.set_xlabel(T("Prediction horizon $k\\Delta t$ (s)", "预测时域 $k\\Delta t$ (s)"))
    ax.set_ylabel(T("Conformal radius $\\hat{q}(k)$ (m)", "共形半径 $\\hat{q}(k)$ (m)"))
    ax.set_title("(a) Step-wise conformal radius ($1-\\alpha$ = %.2f)"
                 % (1 - alpha), fontsize=9)
    ax.legend(loc="upper left", fontsize=7, handlelength=1.3, borderpad=0.3)
    S.tidy(ax, grid_axis="both")

    # (b) 半径 → σ 的正确换算（踩过的坑，值得单独画一格）
    ax = axes[1]
    for i, d in enumerate(dss):
        q = np.asarray(groups[d]["q"], dtype=float)
        t = (np.arange(len(q)) + 1) * DT
        ax.plot(t, q / scale, lw=1.5, color=S.SERIES[i], label=d)
        ax.plot(t, q, lw=0.9, ls=":", color=S.SERIES[i], alpha=0.55)
    ax.set_xlabel(T("Prediction horizon $k\\Delta t$ (s)", "预测时域 $k\\Delta t$ (s)"))
    ax.set_ylabel(T("Equivalent $\\sigma$ scaling (m)", "等效 $\\sigma$ 缩放 (m)"))
    ax.set_title(T("(b) Radius $\\to$ covariance conversion", "(b) 半径 $\\to$ 协方差的换算"), fontsize=9)
    # 注记放在坐标区**外侧下方**：放在区内一定会压住曲线（虚线本来就画得很高）
    ax.text(0.0, -0.265,
            T("$\\sigma' = \\hat{q}\\,\\sigma / \\sqrt{-2\\ln\\alpha}$ "
              "with $\\sqrt{-2\\ln\\alpha}$ = %.3f at $\\alpha$ = %.2f.   "
              "Dotted: raw $\\hat{q}$;  solid: correct $\\sigma$ scaling.\n"
              "Using $\\hat{q}$ directly as a $\\sigma$ multiplier inflates "
              "the predicted density by %.2f$\\times$ and saturates the risk "
              "field.",
              "$\\sigma' = \\hat{q}\\,\\sigma / \\sqrt{-2\\ln\\alpha}$，"
              "其中 $\\alpha$ = %.2f 时 $\\sqrt{-2\\ln\\alpha}$ = %.3f。"
              "点线为原始 $\\hat{q}$，实线为正确的 $\\sigma$ 缩放。\n"
              "直接把 $\\hat{q}$ 当作 $\\sigma$ 的乘子会把预测密度放大 "
              "%.2f 倍，并使风险场饱和。")
            % ((scale, alpha, scale) if not i18n.is_zh()
               else (alpha, scale, scale)),
            transform=ax.transAxes, fontsize=6.6, va="top", ha="left",
            color=S.MUTED)
    ax.set_ylim(0, max(float(np.asarray(groups[d]["q"]).max())
                       for d in dss) * 1.06)
    ax.legend(loc="upper left", fontsize=7, handlelength=1.3, borderpad=0.3,
              ncol=2, columnspacing=0.9)
    S.tidy(ax, grid_axis="both")

    # (c) 3 s 半径与校准集规模
    ax = axes[2]
    q3 = [float(groups[d]["q"][-1]) for d in dss]
    ns = [int(groups[d]["n"]) for d in dss]
    xs = np.arange(len(dss))
    b = ax.bar(xs, q3, width=0.56, color=[S.SERIES[i] for i in range(len(dss))],
               edgecolor="white", linewidth=0.6)
    ax.bar_label(b, fmt="%.2f m", fontsize=6.8, padding=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(dss)
    ax.set_ylabel(T("$\\hat{q}$ at the 3 s horizon (m)", "3 s 时域处的 $\\hat{q}$ (m)"))
    ax.set_ylim(0, max(q3) * 1.30)
    ax.set_title(T("(c) Terminal radius and calibration set size", "(c) 终端半径与校准集规模"), fontsize=9)
    ax2 = ax.twinx()
    ax2.plot(xs, ns, marker="s", ms=5, lw=0, color=S.INK, zorder=8)
    for x, v in zip(xs, ns):
        ax2.annotate("$n$=%d" % v, (x, v), textcoords="offset points",
                     xytext=(0, 7), ha="center", fontsize=6.4, color=S.INK)
    ax2.set_ylabel(T("Calibration windows $n$", "校准窗口数 $n$"), fontsize=8)
    ax2.set_ylim(0, max(ns) * 1.38)
    ax2.spines["top"].set_visible(False)
    S.tidy(ax)

    hi = dss[int(np.argmax(q3))]
    fig.suptitle(T("Conformalised prediction regions: coverage radius grows "
                   "with the horizon, and is largest on %s (%.2f m at 3 s)",
                   "共形预测区域：覆盖半径随时域增长，在 %s 上最大"
                   "（3 s 处 %.2f m）") % (hi, max(q3)),
                 fontsize=10.5, y=0.985)
    fig.subplots_adjust(left=0.050, right=0.952, top=0.845, bottom=0.205,
                        wspace=0.30)
    return save(fig, outdir, "fig_conformal_calibration")


# ===================================================== 图 4：风险场对照

def _data_dir(ds: str, stored: str) -> str:
    """同 plot_scenario_figs.resolve_dir：JSON 里的绝对路径换环境就失效。"""
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from plot_scenario_figs import resolve_dir
    return resolve_dir(ds, stored)


def fig_field_compare(docs: dict, outdir: str, picks=("rounD", "inD")):
    from experiments.viz import background as BG
    rows = [d for d in picks if d in docs]
    fig, axes = plt.subplots(len(rows), 3, figsize=(12.8, 3.70 * len(rows)),
                             squeeze=False)
    tags = "abcdefghi"
    k = 0
    for r, ds in enumerate(rows):
        cases = docs[ds]["cases"]
        # 取概率场与确定性场差异最大的案例，最能说明问题
        case = max(cases, key=lambda c: float(
            np.abs(np.asarray(c["field"]["grid"], dtype=float)
                   - np.asarray(c["field"]["grid_det"], dtype=float)).mean()))
        gp = np.asarray(case["field"]["grid"], dtype=float)
        gd = np.asarray(case["field"]["grid_det"], dtype=float)
        ext = case["field"]["extent"]
        vmax = max(gp.max(), gd.max(), 1e-6)
        dmax = float(np.abs(gp - gd).max())
        ego = next(a for a in case["agents"] if a["is_ego"])
        # 取景只围住"场里真正有值的区域"，否则大片零值把画面撑空
        mask = np.maximum(gp, gd) > 0.03 * vmax
        ys, xs = np.nonzero(mask)
        if len(xs):
            nx, ny = gp.shape[1], gp.shape[0]
            fx = lambda i: ext[0] + (ext[1] - ext[0]) * (i + 0.5) / nx  # noqa: E731
            fy = lambda i: ext[2] + (ext[3] - ext[2]) * (i + 0.5) / ny  # noqa: E731
            pad = 6.0
            vb = (fx(xs.min()) - pad, fx(xs.max()) + pad,
                  fy(ys.min()) - pad, fy(ys.max()) + pad)
        else:
            vb = (ext[0], ext[1], ext[2], ext[3])

        for c, (g, title, cmap, vmin, vm, bg) in enumerate((
                (gp, "Probabilistic field $R_p$", S.risk_cmap(), 0.0, vmax, True),
                (gd, "Deterministic field $R_d$", S.risk_cmap(), 0.0, vmax, True),
                (gp - gd, "Difference $R_p - R_d$", "RdBu_r",
                 -dmax, dmax, False))):
            ax = axes[r][c]
            if bg:
                if not BG.draw(ax, ds, case["recording"],
                               _data_dir(ds, docs[ds].get("data_dir")),
                               darken=0.40):
                    ax.set_facecolor("#20242b")
            else:
                ax.set_facecolor("white")
            im = ax.imshow(g, extent=ext, origin="lower", cmap=cmap,
                           vmin=vmin, vmax=vm, interpolation="bicubic", zorder=2)
            for a in case["agents"]:
                S.obb(ax, a["x"], a["z"], a["yaw"], max(a["l"], 0.6),
                      max(a["w"], 0.4),
                      S.EGO_COLOR if a["is_ego"] else (
                          S.OTHER_COLOR if bg else "none"),
                      S.EGO_EDGE if a["is_ego"] else S.OTHER_EDGE,
                      lw=1.1 if a["is_ego"] else 0.7, zorder=6)
            cb = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.012, aspect=18)
            cb.ax.tick_params(labelsize=6.0)
            cb.outline.set_linewidth(0.5)
            ax.set_xlim(vb[0], vb[1])
            ax.set_ylim(vb[2], vb[3])
            ax.set_aspect("equal")
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title("(%s) %s" % (tags[k], title), fontsize=8.6)
            k += 1
        axes[r][0].set_ylabel(T("%s · ego ID %d\n%s", "%s · 主车 ID %d\n%s")
                              % (ds, ego["id"], case["behavior"]),
                              fontsize=7.4)
        # 把"概率场多覆盖了多少面积"量化出来，不要只让读者看颜色
        thr = 0.3 * vmax
        extra = 100.0 * (float((gp > thr).sum() - (gd > thr).sum())
                         / max(float((gd > thr).sum()), 1.0))
        axes[r][2].text(0.985, 0.025,
                        T("area($R_p$>0.3$\\,R_{\\max}$) is %+.0f%% w.r.t. "
                          "$R_d$",
                          "area($R_p$>0.3$\\,R_{\\max}$) 相对 $R_d$ 为 %+.0f%%")
                        % extra, transform=axes[r][2].transAxes,
                        ha="right", va="bottom", fontsize=6.6, color=S.INK,
                        bbox=dict(boxstyle="round,pad=0.28", facecolor="white",
                                  edgecolor=S.GRID, linewidth=0.5, alpha=0.92))

    # 实测结论：两种场的**高风险面积几乎相同**（见 (c)/(f) 的注记），差异集中在
    # 高风险斑块的边缘——概率场把不确定性沿预测方向铺开、在侧向收紧。写标题时
    # 必须照实说，不能包装成"显著扩大危险区域"。
    fig.suptitle(T("Probabilistic vs. deterministic spatial risk fields at "
                   "the peak-risk instant: the two agree on where the hazard "
                   "is, but the probabilistic field redistributes it along "
                   "the predicted motion (red) and tightens it laterally "
                   "(blue)",
                   "峰值风险时刻的概率风险场与确定性风险场：两者对危险位置的判断"
                   "一致，但概率场沿预测运动方向重新分配风险（红），并在侧向收紧"
                   "（蓝）"), fontsize=10.0, y=0.985)
    fig.subplots_adjust(left=0.048, right=0.985, top=0.885, bottom=0.020,
                        wspace=0.085, hspace=0.135)
    return save(fig, outdir, "fig_risk_field_compare")


# ================================================= 图 5：跨数据集全景

def fig_overview(docs: dict, outdir: str):
    dss = [d for d in DS_ORDER if d in docs]
    data = {d: [s for c in docs[d]["cases"] for s in c["series"]] for d in dss}
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.95))

    # (a) p_hit0 分布
    ax = axes[0]
    vals = [np.asarray([s["p_hit0"] for s in data[d]]) for d in dss]
    parts = ax.violinplot(vals, positions=np.arange(len(dss)), widths=0.72,
                          showmeans=False, showextrema=False)
    for i, b in enumerate(parts["bodies"]):
        b.set_facecolor(S.SERIES[i])
        b.set_alpha(0.42)
        b.set_edgecolor(S.SERIES[i])
        b.set_linewidth(0.8)
    bp = ax.boxplot(vals, positions=np.arange(len(dss)), widths=0.18,
                    patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", lw=1.2),
                    boxprops=dict(facecolor=S.INK, edgecolor=S.INK, lw=0.6),
                    whiskerprops=dict(color=S.INK, lw=0.7),
                    capprops=dict(color=S.INK, lw=0.7))
    del bp
    for i, v in enumerate(vals):
        ax.annotate("$n$=%d" % len(v), (i, 1.03), ha="center", fontsize=6.2,
                    color=S.MUTED)
    ax.set_xticks(np.arange(len(dss)))
    ax.set_xticklabels(dss)
    ax.set_ylabel(T("$P_{\\mathrm{hit}}$ per frame", "逐帧 $P_{\\mathrm{hit}}$"))
    ax.set_ylim(-0.03, 1.10)
    ax.set_title(T("(a) Risk distribution by scenario type", "(a) 按场景类型的风险分布"), fontsize=9)
    S.tidy(ax)

    # (b) 相态占比
    ax = axes[1]
    bottom = np.zeros(len(dss))
    for ph in S.PHASE_ORDER:
        frac = np.array([100.0 * sum(1 for s in data[d] if s["phase"] == ph)
                         / max(len(data[d]), 1) for d in dss])
        ax.bar(range(len(dss)), frac, bottom=bottom, width=0.62,
               color=S.PHASE_COLORS[ph], edgecolor="white", linewidth=0.6,
               label=i18n.phase(ph))
        for i, (b, h) in enumerate(zip(bottom, frac)):
            if h >= 7:
                ax.text(i, b + h / 2, "%.0f%%" % h, ha="center", va="center",
                        fontsize=6.4, color="white", fontweight="bold")
        bottom += frac
    ax.set_xticks(range(len(dss)))
    ax.set_xticklabels(dss)
    ax.set_ylabel(T("Share of frames (%)", "帧数占比 (%)"))
    # 图例放到坐标区外的上方：放在区内无论哪个角都会压住某根柱子的数字标签
    ax.set_ylim(0, 100)
    ax.set_title(T("(b) Four-level phase composition", "(b) 四级相态构成"), fontsize=9, pad=18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=4,
              fontsize=6.6, handlelength=1.1, columnspacing=1.0,
              borderpad=0.3, frameon=False)
    S.tidy(ax)

    # (c) a_e vs p_hit0，按相态着色 —— 分级确实可分
    ax = axes[2]
    for ph in S.PHASE_ORDER:
        xs = [s["p_hit0"] for d in dss for s in data[d] if s["phase"] == ph]
        ys = [s["a_e"] for d in dss for s in data[d] if s["phase"] == ph]
        if not xs:
            continue
        ax.scatter(xs, ys, s=7, alpha=0.52, linewidths=0,
                   color=S.PHASE_COLORS[ph], label="%s ($n$=%d)"
                   % (i18n.phase(ph), len(xs)))
    ax.set_xlabel("$P_{\\mathrm{hit}}$")
    ax.set_ylabel(T("Emergency attainable safety level $A_e$", "紧急动作集可达安全水平 $A_e$"))
    ax.set_xlim(-0.03, 1.03)
    ax.set_title(T("(c) Phase separability in the $(P_{\\mathrm{hit}}, A_e)$ plane", "(c) $(P_{\\mathrm{hit}}, A_e)$ 平面上的相态可分性"),
                 fontsize=9)
    ax.legend(loc="lower left", fontsize=6.4, handlelength=0.9, borderpad=0.3,
              markerscale=1.8, framealpha=0.95)
    S.tidy(ax, grid_axis="both")

    n_all = sum(len(v) for v in data.values())
    fig.suptitle(T("Cross-dataset overview of the spatio-temporal risk "
                   "representation (%d frames from 12 selected cases)",
                   "风险时空表征的跨数据集全景（12 个选定案例共 %d 帧）") % n_all,
                 fontsize=10.5, y=0.985)
    fig.subplots_adjust(left=0.052, right=0.988, top=0.845, bottom=0.115,
                        wspace=0.245)
    return save(fig, outdir, "fig_cross_dataset_overview")


# ================================================================ 入口

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="runs/models")
    ap.add_argument("--paper", default="runs/paper")
    ap.add_argument("--outdir", default="runs/figs")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--lang", default="en", choices=("en", "zh", "both"))
    a = ap.parse_args()

    def load(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)

    docs = {}
    for d in DS_ORDER:
        p = os.path.join(a.paper, "%s.json" % d)
        if os.path.isfile(p):
            docs[d] = load(p)

    want = set(a.only) if a.only else None

    def run(tag, fn, *args):
        if want is None or tag in want:
            fn(*args)

    for lang in (("en", "zh") if a.lang == "both" else (a.lang,)):
        S.apply(lang)
        i18n.set_lang(lang)
        run("ablation", fig_ablation,
            load(os.path.join(a.models, "ablation.json")), a.outdir)
        run("prediction", fig_prediction,
            load(os.path.join(a.models, "pred_compare.json")), a.outdir)
        run("conformal", fig_conformal,
            load(os.path.join(a.models, "conformal_qtp.json")), a.outdir)
        run("field", fig_field_compare, docs, a.outdir)
        run("overview", fig_overview, docs, a.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
