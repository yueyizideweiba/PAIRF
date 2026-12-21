#!/usr/bin/env python
"""论文级出图：风险场三联图 / 四数据集对比 / 概率-确定性消融 / 多模态预测。

图注与标签用英文（投稿常见要求）；需要中文版把 LANG 改成 "zh" 即可。
"""
from __future__ import annotations

import argparse, json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec

LANG = "en"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.8, "grid.linewidth": 0.4, "lines.linewidth": 1.3,
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 160, "savefig.dpi": 320, "savefig.bbox": "tight",
    "mathtext.fontset": "dejavusans",
})

# RiskNet 风格的 jet-like 色标，但低端透明，便于叠在底图上
RISK_CMAP = LinearSegmentedColormap.from_list("risk", [
    (0.00, "#000080"), (0.18, "#0040ff"), (0.36, "#00c0d0"),
    (0.52, "#00d060"), (0.68, "#d0e000"), (0.84, "#ff8000"), (1.00, "#c00000")])

PHASE_COLOR = {"safe": "#2e9e52", "warning": "#e8b63a",
               "danger": "#e2762e", "occurrence": "#c0392b", "impact": "#7b241c"}
PHASE_LABEL = {"safe": "Safe", "warning": "Warning", "danger": "Danger",
               "occurrence": "Unavoidable", "impact": "Impact"}
DS_LABEL = {"inD": "inD (intersection)", "rounD": "rounD (roundabout)",
            "highD": "highD (highway)", "exiD": "exiD (ramp / merge)"}


def vehicle_patch(ax, x, z, yaw, w, l, color, lw=1.0, alpha=1.0, z_order=5):
    c, s = math.cos(yaw), math.sin(yaw)
    # 车体系：前向 =(sin,cos)，左向 =(cos,-sin)
    fwd = np.array([s, c]); left = np.array([c, -s])
    cen = np.array([x, z])
    pts = [cen + fwd * (l / 2) + left * (w / 2), cen + fwd * (l / 2) - left * (w / 2),
           cen - fwd * (l / 2) - left * (w / 2), cen - fwd * (l / 2) + left * (w / 2)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="black",
                         linewidth=lw, alpha=alpha, zorder=z_order))
    ax.arrow(x, z, fwd[0] * l * 0.55, fwd[1] * l * 0.55, head_width=w * 0.35,
             head_length=l * 0.18, fc="black", ec="black", lw=0.5,
             length_includes_head=True, zorder=z_order + 1, alpha=0.75)


def draw_field(ax, fld, show_pred=True, show_avoidable=True, grid_key="grid",
               title=None, vmax=None):
    g = np.asarray(fld[grid_key], dtype=float)
    ex = fld["extent"]
    vmax = vmax or max(0.05, float(g.max()))
    im = ax.imshow(g, origin="lower", extent=ex, cmap=RISK_CMAP,
                   vmin=0.0, vmax=vmax, interpolation="bilinear",
                   aspect="equal", zorder=1)
    if show_avoidable:
        eps = float(fld.get("epsilon_eff") or 0.05)
        ax.contour(np.linspace(ex[0], ex[1], g.shape[1]),
                   np.linspace(ex[2], ex[3], g.shape[0]), g, levels=[eps],
                   colors="white", linewidths=1.1, linestyles="--", zorder=3)
    if show_pred:
        for pid, modes in (fld.get("predictions") or {}).items():
            for m in modes:
                xy = np.asarray(m["xy"], dtype=float)
                ax.plot(xy[:, 0], xy[:, 1], color="white", alpha=0.35 + 0.5 * m["prob"],
                        lw=0.7, zorder=4)
    for a in fld["agents"]:
        col = "#ffffff" if a["is_ego"] else "#d9d9d9"
        vehicle_patch(ax, a["x"], a["z"], a["yaw"], a["w"], a["l"], col,
                      lw=1.1 if a["is_ego"] else 0.7)
        ax.text(a["x"], a["z"] + a["l"] * 0.65, ("Ego" if a["is_ego"] else str(a["id"])),
                color="white", fontsize=6.0, ha="center", va="bottom", zorder=8,
                bbox=dict(fc="black", alpha=0.45, pad=0.8, lw=0))
    ax.set_xlim(ex[0], ex[1]); ax.set_ylim(ex[2], ex[3])
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    if title:
        ax.set_title(title, pad=3)
    return im


def fig_scenario(data, out):
    """Fig.A — 单数据集：关键帧风险场 + 风险时序 + 轨迹。"""
    flds = data["fields"]; ser = data["series"]
    n = len(flds)
    fig = plt.figure(figsize=(3.3 * n, 7.4))
    gs = gridspec.GridSpec(3, n, height_ratios=[1.35, 0.85, 0.95], hspace=0.42,
                           wspace=0.26, figure=fig)
    vmax = max(max(max(r) for r in f["grid"]) for f in flds)
    vmax = max(vmax, 0.05)
    im = None
    for i, f in enumerate(flds):
        ax = fig.add_subplot(gs[0, i])
        im = draw_field(ax, f, vmax=vmax,
                        title="Frame %d   $P_{hit}$=%.2f   %s"
                              % (f["frame"], f["p_hit0"], PHASE_LABEL.get(f["phase"], f["phase"])))
    cax = fig.add_axes([0.92, 0.675, 0.011, 0.20])
    cb = fig.colorbar(im, cax=cax); cb.set_label("Collision probability", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5)

    # 风险时序
    ax2 = fig.add_subplot(gs[1, :])
    fr = [s["frame"] for s in ser]
    p = [s["p_hit0"] for s in ser]
    for i in range(len(fr) - 1):
        ax2.axvspan(fr[i], fr[i + 1], color=PHASE_COLOR.get(ser[i]["phase"], "#ccc"),
                    alpha=0.17, lw=0)
    ax2.bar(fr, p, width=0.9, color="#4a5568", label="$P_{hit}(u_0)$ (ours)")
    ax2.plot(fr, [s["epsilon_eff"] for s in ser], color="#c0392b", lw=1.2, ls="--",
             label=r"$\varepsilon_{eff}$")
    ax2.plot(fr, [s["risk_ttc"] for s in ser], color="#2980b9", lw=1.0, alpha=0.8, label="TTC")
    ax2.plot(fr, [s["risk_thw"] for s in ser], color="#8e44ad", lw=1.0, alpha=0.8, label="THW")
    ax2.plot(fr, [s["risk_rss"] for s in ser], color="#16a085", lw=1.0, alpha=0.8, label="RSS")
    for k in data["keyframes"]:
        ax2.axvline(k, color="black", lw=0.7, ls=":", alpha=0.6)
    ax2.set_xlim(min(fr), max(fr)); ax2.set_ylim(0, 1.02)
    ax2.set_xlabel("Frame"); ax2.set_ylabel("Risk")
    ax2.grid(axis="y", alpha=0.25)
    handles = [Rectangle((0, 0), 1, 1, fc=PHASE_COLOR[k], alpha=0.5)
               for k in ("safe", "warning", "danger", "occurrence")]
    h0, l0 = ax2.get_legend_handles_labels()
    ax2.legend(handles + h0,
               [PHASE_LABEL[k] for k in ("safe", "warning", "danger", "occurrence")] + l0,
               ncol=9, frameon=False, fontsize=6.4, columnspacing=0.8,
               loc="lower center", bbox_to_anchor=(0.5, 1.01))

    # 轨迹
    ax3 = fig.add_subplot(gs[2, :])
    ego = int(data["ego"])
    for tid, pts in data["tracks"].items():
        arr = np.asarray(pts, dtype=float)
        is_ego = int(tid) == ego
        ax3.plot(arr[:, 1], arr[:, 2], lw=1.8 if is_ego else 1.0,
                 color="#c0392b" if is_ego else None, alpha=0.95 if is_ego else 0.65,
                 label=("Ego %d" % ego) if is_ego else ("ID %s" % tid), zorder=5 if is_ego else 3)
        ax3.scatter(arr[-1, 1], arr[-1, 2], s=16 if is_ego else 9,
                    color="#c0392b" if is_ego else "gray", zorder=6)
    ax3.set_xlabel("X (m)"); ax3.set_ylabel("Y (m)")
    ax3.legend(ncol=8, frameon=False, fontsize=6.4, loc="lower center",
               bbox_to_anchor=(0.5, 1.0))
    ax3.grid(alpha=0.25)
    # 按实际轨迹范围裁剪：默认 datalim 会把坐标轴拉到整段道路，
    # 真正的交互区被压成一小团看不清
    allp = np.concatenate([np.asarray(v, float)[:, 1:3] for v in data["tracks"].values()])
    pad = 0.08 * max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1]), 10.0)
    ax3.set_xlim(allp[:, 0].min() - pad, allp[:, 0].max() + pad)
    ax3.set_ylim(allp[:, 1].min() - pad, allp[:, 1].max() + pad)
    ax3.set_aspect("equal", adjustable="box")
    fig.suptitle("%s   —   recording %d, ego %d"
                 % (DS_LABEL.get(data["dataset"], data["dataset"]),
                    data["recording"], ego), y=0.985, fontsize=10)
    fig.savefig(out); plt.close(fig)
    return out


def fig_ablation(data, out):
    """Fig.B — 概率场 vs 确定性场 vs 差值（最高风险关键帧）。"""
    f = max(data["fields"], key=lambda x: x["p_hit0"])
    gp = np.asarray(f["grid"], float); gd = np.asarray(f["grid_det"], float)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5))
    vmax = max(0.05, gp.max(), gd.max())
    draw_field(axes[0], f, grid_key="grid", vmax=vmax, show_pred=False,
               title="(a) Probabilistic risk field")
    draw_field(axes[1], f, grid_key="grid_det", vmax=vmax, show_pred=False,
               title="(b) Deterministic risk field")
    d = gp - gd
    ex = f["extent"]
    m = float(np.abs(d).max()) or 1.0
    im = axes[2].imshow(d, origin="lower", extent=ex, cmap="RdBu_r", vmin=-m, vmax=m,
                        interpolation="bilinear", aspect="equal")
    for a in f["agents"]:
        vehicle_patch(axes[2], a["x"], a["z"], a["yaw"], a["w"], a["l"],
                      "#ffffff" if a["is_ego"] else "#d9d9d9", lw=0.7)
    axes[2].set_xlabel("X (m)"); axes[2].set_ylabel("Y (m)")
    axes[2].set_title("(c) Difference (a) − (b)", pad=3)
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.03).ax.tick_params(labelsize=6.5)
    fig.suptitle("%s, frame %d: ignoring predictive uncertainty shrinks the risk region"
                 % (DS_LABEL.get(data["dataset"], data["dataset"]), f["frame"]),
                 y=1.02, fontsize=9.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
    return out


def fig_compare(datas, out):
    """Fig.C — 四数据集风险时序 + 相态分布 + 可规避集面积。"""
    fig = plt.figure(figsize=(11.0, 6.6))
    gs = gridspec.GridSpec(len(datas), 3, width_ratios=[2.5, 0.78, 0.78],
                           hspace=0.52, wspace=0.3, figure=fig)
    for i, d in enumerate(datas):
        ser = d["series"]; fr = [s["frame"] for s in ser]
        ax = fig.add_subplot(gs[i, 0])
        for j in range(len(fr) - 1):
            ax.axvspan(fr[j], fr[j + 1], color=PHASE_COLOR.get(ser[j]["phase"], "#ccc"),
                       alpha=0.17, lw=0)
        ax.bar(fr, [s["p_hit0"] for s in ser], width=0.9, color="#4a5568")
        ax.plot(fr, [s["epsilon_eff"] for s in ser], color="#c0392b", lw=1.1, ls="--")
        ax.set_xlim(min(fr), max(fr)); ax.set_ylim(0, 1.02)
        ax.set_ylabel("$P_{hit}$")
        ax.text(0.012, 0.88, DS_LABEL.get(d["dataset"], d["dataset"]),
                transform=ax.transAxes, fontsize=8, va="top",
                bbox=dict(fc="white", alpha=0.75, pad=1.5, lw=0))
        ax.grid(axis="y", alpha=0.22)
        if i == len(datas) - 1:
            ax.set_xlabel("Frame")

        ax2 = fig.add_subplot(gs[i, 1])
        cnt = {}
        for s in ser:
            cnt[s["phase"]] = cnt.get(s["phase"], 0) + 1
        ks = [k for k in ("safe", "warning", "danger", "occurrence", "impact") if k in cnt]
        left = 0
        for k in ks:
            v = cnt[k] / len(ser)
            ax2.barh([0], [v], left=left, color=PHASE_COLOR[k], height=0.55)
            if v > 0.1:
                ax2.text(left + v / 2, 0, "%d%%" % round(v * 100), ha="center",
                         va="center", fontsize=6.3, color="white")
            left += v
        ax2.set_xlim(0, 1); ax2.set_yticks([]); ax2.set_xticks([0, 0.5, 1])
        ax2.set_xticklabels(["0", "50%", "100%"])
        ax2.spines["left"].set_visible(False)
        if i == 0:
            ax2.set_title("Phase distribution", fontsize=8)

        ax3 = fig.add_subplot(gs[i, 2])
        ar = [f["avoidable_area_ratio"] for f in d["fields"]]
        kf = [f["frame"] for f in d["fields"]]
        ax3.bar(range(len(ar)), ar, color="#2980b9", width=0.6)
        ax3.set_xticks(range(len(ar))); ax3.set_xticklabels(["f%d" % k for k in kf], fontsize=6.3)
        ax3.set_ylim(0, 1); ax3.grid(axis="y", alpha=0.22)
        if i == 0:
            ax3.set_title(r"Avoidable set $|A_{1-\varepsilon}|$", fontsize=8)
    handles = [Rectangle((0, 0), 1, 1, fc=PHASE_COLOR[k], alpha=0.6)
               for k in ("safe", "warning", "danger", "occurrence")]
    fig.legend(handles, [PHASE_LABEL[k] for k in ("safe", "warning", "danger", "occurrence")],
               ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.015),
               fontsize=8)
    fig.suptitle("Cross-dataset risk quantification with a single parameter set",
                 y=0.975, fontsize=10.5)
    fig.savefig(out); plt.close(fig)
    return out


def fig_prediction(data, out):
    """Fig.D — 多模态预测 + 共形区域（关键帧，按参与者分面）。"""
    f = max(data["fields"], key=lambda x: x["p_hit0"])
    preds = f.get("predictions") or {}
    ids = sorted(preds, key=lambda k: -max(m["prob"] for m in preds[k]))[:4]
    if not ids:
        return None
    fig, axes = plt.subplots(1, len(ids), figsize=(3.0 * len(ids), 3.1), squeeze=False)
    byid = {str(a["id"]): a for a in f["agents"]}
    for ax, pid in zip(axes[0], ids):
        modes = sorted(preds[pid], key=lambda m: m["prob"])
        a = byid.get(str(pid))
        for m in modes:
            xy = np.asarray(m["xy"], float)
            al = 0.3 + 0.65 * m["prob"]
            col = plt.cm.viridis(m["prob"])
            sig = m.get("sigma_steps") or [m["sigma"]] * len(xy)
            # 逐步共形半径画成张开的管道（这才是 q̂_t 的真实形状）
            th = np.linspace(0, 2 * np.pi, 48)
            for t in range(0, len(xy), max(1, len(xy) // 7)):
                r = float(sig[min(t, len(sig) - 1)])
                ax.fill(xy[t, 0] + r * np.cos(th), xy[t, 1] + r * np.sin(th),
                        color=col, alpha=0.10 * al, lw=0, zorder=2)
            r = float(sig[-1])
            ax.plot(xy[-1, 0] + r * np.cos(th), xy[-1, 1] + r * np.sin(th),
                    "--", color=col, lw=0.8, alpha=al, zorder=3)
            ax.plot(xy[:, 0], xy[:, 1], "-o", ms=2.0, lw=1.2, alpha=al, color=col, zorder=4)
        if a:
            vehicle_patch(ax, a["x"], a["z"], a["yaw"], a["w"], a["l"], "#e74c3c", lw=0.9)
        ego = next((x for x in f["agents"] if x["is_ego"]), None)
        if ego:
            vehicle_patch(ax, ego["x"], ego["z"], ego["yaw"], ego["w"], ego["l"],
                          "#3498db", lw=0.9)
        ax.set_title("Agent %s  ($\\hat{q}\\sigma$=%.1f m @3 s)" % (pid, modes[-1]["sigma"]),
                     fontsize=8)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        ax.grid(alpha=0.25); ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle("%s, frame %d: multimodal predictions with conformal regions "
                 "(shaded: step-wise conformal tube, dashed: 3 s boundary); blue = ego"
                 % (DS_LABEL.get(data["dataset"], data["dataset"]), f["frame"]),
                 y=1.04, fontsize=9)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    datas = []
    for p in a.inputs:
        with open(p, encoding="utf-8") as fh:
            datas.append(json.load(fh))
    for d in datas:
        ds = d["dataset"]
        print(" ", fig_scenario(d, os.path.join(a.outdir, "fig_scenario_%s.png" % ds)))
        print(" ", fig_ablation(d, os.path.join(a.outdir, "fig_ablation_%s.png" % ds)))
        r = fig_prediction(d, os.path.join(a.outdir, "fig_prediction_%s.png" % ds))
        if r:
            print(" ", r)
    print(" ", fig_compare(datas, os.path.join(a.outdir, "fig_compare_datasets.png")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
