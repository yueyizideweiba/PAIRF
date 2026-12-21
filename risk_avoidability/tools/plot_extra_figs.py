# -*- coding: utf-8 -*-
"""论文补充图（4 张）：把"为什么这样设计"用可执行的数据画出来。

    python tools/plot_extra_figs.py --lang both

产物（`runs/figs/`）:
    fig_extra_resolution_{en,zh}        可判定性与估计量的分辨率墙
    fig_extra_action_conditioned_{en,zh} 动作条件求解语义（反例）
    fig_extra_phase_timeline_{en,zh}    12 个实测案例的相态时序带
    fig_extra_eps_sensitivity_{en,zh}   风险预算 ε 对判别力的影响

前两张真调 `action_conditioned_solver`；后两张用 `runs/paper/*.json` 的逐帧记录。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.patches import Rectangle             # noqa: E402

from experiments.viz import i18n, style              # noqa: E402

OUT = os.path.join(ROOT, "runs", "figs")

DT = 0.1
HORIZON = 3.0
N_STEP = int(round(HORIZON / DT))
PARAMS = {"mu": 0.5, "cap_brake_mps2": 4.9, "cap_lat_mps2": 4.9,
          "a_comfort_mps2": 3.0, "a_lat_comfort_mps2": 3.0, "t_react": 0.7,
          "jerk_mps3": 20.0}

T = i18n.T


# ------------------------------------------------------------------ 求解器小工具
def _state(tid, x, z, vx, vz, dims=(2.0, 1.6, 4.5)):
    from experiments.scene_contract import TrackState
    return TrackState(track_id=tid, frame=0, timestamp=0.0, position=(x, z),
                      velocity=(vx, vz), acceleration=(0.0, 0.0),
                      yaw=math.atan2(vx, vz) if (vx or vz) else 0.0,
                      dimensions=dims, cls="vehicle")


def _ctx(ego, others):
    from experiments.scene_contract import (MapData, OcclusionSpec, OnlineContext)
    tracks = {0: {0: ego}}
    for tid, st in others.items():
        tracks[tid] = {0: st}
    return OnlineContext(dataset="synthetic", recording_id=1, fps=1.0 / DT, ego_id=0,
                         frame=0, history_frames=(0,), tracks=tracks,
                         track_ids=tuple(sorted(tracks)), map=MapData(),
                         occlusion=OcclusionSpec(), provenance={"figure": True})


def _batch(agent_id, paths, probs, p_u, sigma_m=0.3):
    from experiments.prediction.predictor import PredictionBatch, TrajectoryMode
    modes = [TrajectoryMode(mode_id=i, xy=[list(pt) for pt in path], prob=float(p),
                            sigma_m=float(sigma_m), source="figure")
             for i, (path, p) in enumerate(zip(paths, probs))]
    b = PredictionBatch(model_type="figure", checkpoint_id="figure", calibration_id=None,
                        dataset="synthetic", recording_id=1, ego_id=int(agent_id),
                        frame=0, horizon_s=HORIZON, dt=DT, k=len(modes),
                        coordinate_transform={"origin": [0.0, 0.0], "yaw": 0.0,
                                              "scale_m": 1.0, "frame": "world_xz"},
                        modes=modes, p_unknown=float(p_u))
    b.check()
    return b


def _static(x, z):
    return [[x, z] for _ in range(N_STEP)]


def _solve(ego_xz, ego_v, others, paths, probs, sigma_m, estimator, eps=0.05,
           spm=4):
    from experiments.solver import action_conditioned_solver as ACS
    ego = _state(0, ego_xz[0], ego_xz[1], 0.0, ego_v)
    ctx = _ctx(ego, {i + 1: _state(i + 1, x, z, 0.0, 0.0)
                     for i, (x, z) in enumerate(others)})
    b = _batch(1, paths, probs, 0.0, sigma_m=sigma_m)
    return ACS.solve(ctx, {1: b}, PARAMS, horizon_s=HORIZON, dt=DT, epsilon=eps,
                     samples_per_mode=spm, estimator=estimator)


# ------------------------------------------------------------------ 图 1 分辨率墙
def fig_resolution(lang):
    lam = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    p_mode = 1.0 / 6.0
    # 每个模态的 h_k 只能取 0,1/4,...,1，故 P_hit = sum_k p_k h_k 的支撑是有限格点。
    # 6 个模态各 5 档，用逐维卷积枚举全部可取值。
    acc = {0.0}
    for _ in range(6):
        nxt = set()
        for v in acc:
            for l in lam:
                nxt.add(round(v + p_mode * l, 9))
        acc = nxt
    grid = np.array(sorted(acc))

    ys = np.arange(0.0, 6.01, 0.25)
    ana, mc = [], []
    for y in ys:
        ana.append(_solve((0.0, 0.0), 12.0, [(0.0, 40.0)], [_static(y, 40.0)],
                          [1.0], 0.6, "analytic").p_hit0)
        mc.append(_solve((0.0, 0.0), 12.0, [(0.0, 40.0)], [_static(y, 40.0)],
                         [1.0], 0.6, "mc").p_hit0)
    ana, mc = np.array(ana), np.array(mc)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.80),
                             gridspec_kw={"width_ratios": [1.0, 1.30]})

    # (a) 取值格点：把"估计量能报出哪些数"画成一把尺子
    ax = axes[0]
    ax.set_xlim(-0.010, 0.150)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    ruler_y = 0.42
    ax.annotate("", xy=(0.148, ruler_y), xytext=(-0.006, ruler_y),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=style.INK))
    sel = grid[grid <= 0.148]
    for v in sel:
        ax.plot([v, v], [ruler_y - 0.055, ruler_y], color=style.ACCENT2, lw=1.0)
        ax.text(v, ruler_y - 0.10, "%.3f" % v, ha="center", va="top",
                fontsize=6.6, color=style.INK)

    # 不可达区间：除 0 之外，估计量报不出 (0, 1/24) 里的任何值
    ax.add_patch(Rectangle((0.0, ruler_y - 0.028), p_mode * 0.25, 0.056,
                           fc=style.ACCENT2, alpha=0.16, lw=0))
    ax.annotate("",
                xy=(0.0, ruler_y + 0.30), xytext=(p_mode * 0.25, ruler_y + 0.30),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color=style.ACCENT2))
    ax.text(p_mode * 0.125, ruler_y + 0.335,
            T("unreachable: $(0,\\ p_k/S)$", "不可达区间 $(0,\\ p_k/S)$"),
            ha="center", fontsize=7.0, color=style.ACCENT2)

    # 两个阈值
    ax.plot([0.01, 0.01], [ruler_y - 0.22, ruler_y + 0.16], color=style.ACCENT3,
            lw=1.6)
    ax.text(0.0125, ruler_y - 0.26,
            T("$\\varepsilon$ after KG tightening $=0.01$",
              "知识图谱收紧后的 $\\varepsilon=0.01$"),
            fontsize=7.0, color=style.ACCENT3, ha="left", va="top")
    ax.plot([0.05, 0.05], [ruler_y - 0.16, ruler_y + 0.10], color=style.MUTED,
            lw=1.2, ls=(0, (3, 2)))
    ax.text(0.052, ruler_y + 0.115, "$\\varepsilon_0=0.05$", fontsize=7.0,
            color=style.MUTED)

    ax.text(0.0, 0.94, T("(a) values a counter can report",
                         "(a) 计数型估计量能报出的数"),
            fontsize=9.0, color=style.INK, fontweight="bold")
    ax.text(0.0, 0.855,
            T("6 modes x 4 samples/mode $\\rightarrow$ spacing $%.4f$",
              "6 模态 × 每模态 4 条样本 $\\rightarrow$ 格点间距 $%.4f$")
            % (p_mode * 0.25),
            fontsize=7.4, color=style.MUTED)

    # (b) 同一几何下两条估计曲线
    ax = axes[1]
    ax.plot(ys, ana, color=style.ACCENT, lw=1.5,
            label=T("closed-form Gaussian integral", "闭式高斯积分"))
    ax.step(ys, mc, where="mid", color=style.ACCENT2, lw=1.2,
            label=T("sample-collision ratio (4 samples)", "样本碰撞比例（4 条样本）"))
    for e, ls, dy in ((0.05, (0, (1, 1.6)), 0.012), (0.01, (0, (4, 2)), 0.012)):
        ax.axhline(e, color=style.MUTED, lw=0.7, ls=ls)
    ax.annotate("$\\varepsilon_0=0.05$", xy=(3.35, 0.05), xytext=(3.45, 0.115),
                fontsize=7.0, color=style.MUTED,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=style.MUTED))
    ax.annotate("$\\varepsilon=0.01$", xy=(4.75, 0.01), xytext=(4.95, 0.135),
                fontsize=7.0, color=style.MUTED,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=style.MUTED))
    ax.set_xlim(0, 6.3)
    ax.set_ylim(-0.03, 0.92)
    ax.set_xlabel(T("lateral offset of the other vehicle  $y$ (m)",
                    "他车横向偏移 $y$（m）"))
    ax.set_ylabel("$P_{hit}$")
    ax.set_title(T("(b) Same geometry, two estimators", "(b) 同一几何、两种估计量"),
                 loc="left")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(True, color=style.GRID, lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.17, wspace=0.22)
    return fig, {"ys": ys.tolist(), "analytic": ana.tolist(), "mc": mc.tolist(),
                 "lattice_n": int(grid.size)}


# ------------------------------------------------- 图 2 动作条件语义（反例）
def _two_world(d, estimator="analytic"):
    res = _solve((0.0, 0.0), 12.0, [(d, 22.0), (-d, 22.0)],
                 [_static(d, 22.0), _static(-d, 22.0)], [0.5, 0.5], 0.3, estimator)
    # 旧语义：每个模态各自挑一个能躲开它的动作，再把成功模态的质量相加
    ok = []
    for key in ("1:mode0", "1:mode1"):
        ok.append(any(r.h_by_mode.get(key, 1.0) <= 0.05 for r in res.action_risks))
    a_old = 0.5 * sum(ok)
    return res, a_old


def fig_action_conditioned(lang):
    res, a_old0 = _two_world(1.0)
    ds = np.round(np.arange(0.7, 2.21, 0.10), 3)
    a_new, a_old = [], []
    for d in ds:
        r, o = _two_world(float(d))
        a_new.append(r.a_e)
        a_old.append(o)
    a_new, a_old = np.array(a_new), np.array(a_old)

    best = min(res.action_risks, key=lambda r: r.p_hit)
    h0 = best.h_by_mode["1:mode0"]
    h1 = best.h_by_mode["1:mode1"]

    fig = plt.figure(figsize=(7.4, 2.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.45, 0.95], wspace=0.40)

    # (a) 构型
    ax = fig.add_subplot(gs[0, 0])
    ax.add_patch(Rectangle((-4.0, -2.4), 8.0, 9.6, fc="#eef1f4", ec="none"))
    ax.plot([0, 0], [-2.4, 7.2], color="white", lw=1.1, ls=(0, (5, 4)))
    ax.add_patch(Rectangle((-0.95, -0.4), 1.9, 4.4, fc=style.EGO_COLOR,
                           ec=style.EGO_EDGE, lw=0.8))
    ax.annotate("", xy=(0, 5.4), xytext=(0, 4.0),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=style.EGO_EDGE))
    ax.text(1.2, 4.2, "$v_0=12$ m/s", fontsize=7.0, color=style.EGO_EDGE,
            ha="left", va="center")
    for sx, col, lab, tx, ha in (
            (1.0, style.ACCENT2, T("world 0  $\\pi_0=0.5$", "世界 0  $\\pi_0=0.5$"),
             2.3, "left"),
            (-1.0, style.ACCENT, T("world 1  $\\pi_1=0.5$", "世界 1  $\\pi_1=0.5$"),
             -2.3, "right")):
        ax.add_patch(Rectangle((sx - 0.65, 9.0), 1.3, 4.4, fc=col, ec="none",
                               alpha=0.78))
        ax.annotate(lab, xy=(sx + (0.75 if sx > 0 else -0.75), 11.2),
                    xytext=(tx, 11.2), fontsize=6.8, color=col, ha=ha,
                    va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=col))
    ax.annotate("", xy=(1.0, 8.1), xytext=(-1.0, 8.1),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color=style.MUTED))
    ax.text(0.0, 8.25, "$2d$", fontsize=7.0, color=style.MUTED, ha="center",
            va="bottom")
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(-2.4, 15.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(T("(a) two equiprobable worlds", "(a) 两个等概率世界"), loc="left")

    # (b) 两种语义的 A_e 随半间距变化
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(ds, a_old, "-", color=style.ACCENT2, lw=1.5,
            label=T("per-mode, then add up masses", "逐模态各选动作再相加"))
    ax.plot(ds, a_new, "-", color=style.ACCENT3, lw=1.5,
            label=T("one action across all modes", "同一动作跨全部模态"))
    ax.axhline(1.0 - 0.05, color=style.MUTED, lw=0.7, ls=(0, (4, 2)))
    ax.text(0.72, 0.965, "$1-\\varepsilon$", fontsize=7.0, color=style.MUTED)
    ax.set_xlim(0.65, 2.25)
    ax.set_ylim(-0.03, 1.10)
    ax.set_xlabel(T("half separation  $d$ (m)", "半间距 $d$（m）"))
    ax.set_ylabel("$A_e$")
    ax.set_title(T("(b) avoidable mass under two semantics",
                   "(b) 两种语义下的可规避质量"), loc="left")
    ax.text(2.20, 1.045, T("per-mode, then add up masses",
                           "逐模态各选动作再相加"), ha="right", fontsize=6.9,
            color=style.ACCENT2)
    ax.text(2.20, 0.435, T("one action across all modes",
                           "同一动作跨全部模态"), ha="right", fontsize=6.9,
            color=style.ACCENT3)
    ax.grid(True, color=style.GRID, lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)

    # (c) 最优单一动作的模态分解
    ax = fig.add_subplot(gs[0, 2])
    parts = [0.5 * h0, 0.5 * h1]
    ax.bar([0], [parts[0]], color=style.ACCENT2, width=0.5, lw=0)
    ax.bar([0], [parts[1]], bottom=[parts[0]], color=style.ACCENT, width=0.5, lw=0)
    ax.text(0.33, parts[0] / 2, "$\\pi_0h_0$", fontsize=7.2,
            color=style.ACCENT2, va="center")
    ax.text(0.33, parts[0] + parts[1] / 2, "$\\pi_1h_1$", fontsize=7.2,
            color=style.ACCENT, va="center")
    ax.text(0.0, parts[0] + parts[1] + 0.03, "$P_{hit}=%.2f$" % (sum(parts)),
            ha="center", fontsize=7.6, color=style.INK)
    ax.set_xlim(-0.55, 1.75)
    ax.set_ylim(0, 1.12)
    ax.set_xticks([0])
    ax.set_xticklabels([T("best single action", "最优单一动作")], fontsize=7.6)
    ax.set_ylabel("$P_{hit}(u)$")
    ax.set_title(T("(c) split at $d=1$ m", "(c) $d=1$ m 处的分解"), loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    fig.subplots_adjust(left=0.035, right=0.985, top=0.88, bottom=0.18)
    return fig, {"a_e": res.a_e, "p_hit0": res.p_hit0, "a_c": res.a_c,
                 "a_old_at1": a_old0, "d": ds.tolist(),
                 "a_new": a_new.tolist(), "a_old": a_old.tolist(),
                 "h0": h0, "h1": h1}


# ------------------------------------------------- 读 runs/paper/*.json
def _load_series():
    out = {}
    for ds in ("highD", "inD", "rounD", "exiD"):
        p = os.path.join(ROOT, "runs", "paper", ds + ".json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        out[ds] = [(c.get("recording"), c.get("ego"), c["series"]) for c in d["cases"]]
    return out


def _phase_of(p_hit0, a_c, a_e, eps):
    if p_hit0 <= eps:
        return "safe"
    if a_c >= 1.0 - eps:
        return "warning"
    if a_e >= 1.0 - eps:
        return "danger"
    return "occurrence"


# ------------------------------------------------- 图 3 相态时序带
def fig_phase_timeline(lang):
    data = _load_series()
    order = [d for d in ("highD", "inD", "rounD", "exiD") if d in data]
    fig, ax = plt.subplots(figsize=(7.4, 3.05))
    ypos, ylabels = [], []
    row = 0.0
    for ds in order:
        for k, (rec, ego, ser) in enumerate(data[ds]):
            for i, s in enumerate(ser):
                ax.add_patch(Rectangle((s["t_s"] - 0.008, row - 0.36), 0.09, 0.72,
                                       fc=style.PHASE_COLORS[s["phase"]], lw=0))
            ypos.append(row)
            ylabels.append("%s r%s e%s" % (ds, rec, ego))
            row += 1.0
        row += 0.55
        ax.axhline(row - 0.78, color=style.GRID, lw=0.6)

    handles = [Rectangle((0, 0), 1, 1, fc=style.PHASE_COLORS[p], lw=0)
               for p in style.PHASE_ORDER]
    labels = [i18n.phase(p) for p in style.PHASE_ORDER]
    ax.legend(handles, labels, ncol=4, frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, -0.30))
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels, fontsize=6.8)
    ax.set_ylim(row - 0.7, -0.7)
    ax.set_xlim(0, max(s["t_s"] for ds in order for _, _, ser in data[ds]
                       for s in ser) + 0.2)
    ax.set_xlabel(T("time within the case (s)", "案例内时间（s）"))
    ax.set_title(T("Phase evolution of 12 recorded cases (12 cases x ~125 frames)",
                   "12 个实测案例的相态演化（12 案例 × 约 125 帧）"), loc="left")
    ax.grid(True, axis="x", color=style.GRID, lw=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.90, bottom=0.24)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    return fig, {"rows": len(ypos)}


# ------------------------------------------------- 图 4 ε 敏感性
def fig_eps_sensitivity(lang):
    data = _load_series()
    order = [d for d in ("highD", "inD", "rounD", "exiD") if d in data]
    eps_grid = np.round(np.arange(0.005, 0.2005, 0.005), 4)

    # 先自查：用记录的 epsilon_eff 复算相态，必须与产物一致
    mism = 0
    total = 0
    for ds in order:
        for _, _, ser in data[ds]:
            for s in ser:
                e = max(s["epsilon_eff"], s["p_unknown"])
                if _phase_of(s["p_hit0"], s["a_c"], s["a_e"], e) != s["phase"]:
                    mism += 1
                total += 1
    print("  [eps-sensitivity] phase re-derivation mismatches: %d / %d" % (mism, total))

    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.4), sharey=True)
    cmap = {"safe": style.PHASE_COLORS["safe"],
            "warning": style.PHASE_COLORS["warning"],
            "danger": style.PHASE_COLORS["danger"],
            "occurrence": style.PHASE_COLORS["occurrence"]}
    for ax, ds in zip(axes, order):
        frames = [s for _, _, ser in data[ds] for s in ser]
        mat = np.zeros((len(eps_grid), 4))
        for i, e in enumerate(eps_grid):
            cnt = {"safe": 0, "warning": 0, "danger": 0, "occurrence": 0}
            for s in frames:
                ee = max(e, s["p_unknown"])
                cnt[_phase_of(s["p_hit0"], s["a_c"], s["a_e"], ee)] += 1
            tot = sum(cnt.values()) or 1
            for j, p in enumerate(style.PHASE_ORDER):
                mat[i, j] = cnt[p] / tot
        bottom = np.zeros(len(eps_grid))
        for j, p in enumerate(style.PHASE_ORDER):
            ax.bar(eps_grid, mat[:, j], bottom=bottom, width=0.0053,
                   color=cmap[p], lw=0)
            bottom += mat[:, j]
        ax.set_xlim(0, 0.2)
        ax.set_ylim(0, 1)
        ax.set_title(i18n.scene(ds), loc="left", fontsize=8.4)
        ax.set_xticks([0.0, 0.1, 0.2])
        ax.set_xticklabels(["0", "0.1", "0.2"])
        ax.axvline(0.05, color=style.INK, lw=0.7, ls=(0, (4, 2)))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(T("share of frames", "帧数占比"))
    fig.text(0.5, 0.115, T("risk budget $\\varepsilon$  (dashed: $\\varepsilon=0.05$)",
                          "风险预算 $\\varepsilon$（虚线为 $\\varepsilon=0.05$）"),
             ha="center", fontsize=8.4)
    handles = [Rectangle((0, 0), 1, 1, fc=cmap[p], lw=0) for p in style.PHASE_ORDER]
    labels = [i18n.phase(p) for p in style.PHASE_ORDER]
    fig.legend(handles, labels, ncol=4, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, -0.02), fontsize=7.6)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.86, bottom=0.30, wspace=0.14)
    return fig, {"mismatch": mism, "total": total}


# ------------------------------------------------------------------ 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="both", choices=["en", "zh", "both"])
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    langs = ["en", "zh"] if args.lang == "both" else [args.lang]
    only = set(x for x in args.only.split(",") if x)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "runs", "models"), exist_ok=True)

    jobs = [("resolution", fig_resolution),
            ("action_conditioned", fig_action_conditioned),
            ("phase_timeline", fig_phase_timeline),
            ("eps_sensitivity", fig_eps_sensitivity)]
    meta = {}
    for name, fn in jobs:
        if only and name not in only:
            continue
        for lang in langs:
            style.apply(lang)
            i18n.set_lang(lang)
            print("[figure] %s (%s)" % (name, lang))
            fig, info = fn(lang)
            base = os.path.join(OUT, "fig_extra_%s_%s" % (name, lang))
            fig.savefig(base + ".png", dpi=330)
            fig.savefig(base + ".pdf")
            plt.close(fig)
            meta.setdefault(name, {})[lang] = info
    with open(os.path.join(ROOT, "runs", "models", "extra_figs.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
