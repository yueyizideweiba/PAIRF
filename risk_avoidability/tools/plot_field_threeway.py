#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""三口径空间风险场对照图 —— 回答"为什么风险区是一条长红带"。

三列只差一件事：**自车自己算不算进去**。

  (1) 静止自车场 R_s(x)   把自车冻结在格点 x，对他车未来 3 s 的预测轨迹求接触概率。
      数学上等于"他车预测走廊的扫描包络"，与自车无关；在高速/匝道上就是一条沿车道
      的长条，而且它的长度由显示窗口决定，换窗口就换长度 —— 说明该量不是良定义的
      风险，只是占据密度的空间投影。这是 DRIFT、RiskNet 一类"场内积分量"共有的形态。
  (2) 不动作场 R_0(x)     自车放在 x 但**保持当前速度**继续走 3 s。长条碎成有限几块：
      只有自车真的会驶入、且他车也真的会到的地方才亮。
  (3) 可保证场 A(x)       自车放在 x 并允许取紧急动作集 U_e 中最好的那个：
      A(x) = min_{u∈U_e} P_hit(x, u)。这是"躲不开"的部分，边界是闭合的。

三张图用同一个估计量（同一个 mode_contact_probability、同一套共形校准后的 σ、
同一 3 s 时域并集），差别只有自车的运动假设，所以面积/形状的差异可归因于口径本身。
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
from matplotlib import gridspec  # noqa: E402

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from experiments.viz import background as BG, i18n, style as S  # noqa: E402

BEH = {
    "Car-following (go straight)": "跟驰直行",
    "Deceleration in car-following": "跟驰减速",
    "Lane change to the left": "向左变道",
    "Lane change to the right": "向右变道",
    "Merging into the circular lane": "汇入环道",
    "Entering / exiting the roundabout": "进出环岛",
    "Circulating through the roundabout": "绕行通过",
    "Turning left": "左转",
    "Turning right": "右转",
}

COLS = [
    ("R_static",
     "Frozen ego: predicted-occupancy envelope",
     "静止自车：他人预测走廊的扫描包络"),
    ("R0",
     "No-action field $R_0$ (ego keeps its speed)",
     "不动作场 $R_0$（自车保持当前速度）"),
    ("A",
     "Guaranteed field $A(x)=\\min_{u\\in\\mathcal{U}_e}P_{\\mathrm{hit}}(x,u)$",
     "可保证场 $A(x)=\\min_{u\\in\\mathcal{U}_e}P_{\\mathrm{hit}}(x,u)$"),
]


def _dirs(ds: str):
    return REG.resolve_data_dir(ds, C.load_config())


def draw_panel(ax, ds, case, fld, key, vmax, dd):
    xs = np.asarray(fld["xs"])
    zs = np.asarray(fld["zs"])
    ext = [float(xs[0]), float(xs[-1]), float(zs[0]), float(zs[-1])]
    dx, dz = np.diff(xs).mean(), np.diff(zs).mean()
    grid_extent = [xs[0]-dx/2, xs[-1]+dx/2, zs[0]-dz/2, zs[-1]+dz/2]
    if not BG.draw(ax, ds, int(case["recording"]), dd, darken=0.45, zorder=0):
        ax.set_facecolor("#20242b")
    # 取景框裁到底图实际覆盖范围，否则超出正射影像的那一条会露出白底
    be = BG.extent_of(ds, int(case["recording"]), dd)
    if be:
        ext = [max(ext[0], float(be[0])), min(ext[1], float(be[1])),
               max(ext[2], min(be[2:])), min(ext[3], max(be[2:]))]
    g = np.asarray(fld[key])
    im = ax.imshow(g, extent=grid_extent, origin="lower", cmap=S.risk_cmap(),
                   vmin=0.0, vmax=vmax, interpolation="bicubic",
                   alpha=0.78, zorder=2)
    for a in case["agents"]:
        if a["is_ego"]:
            fc, ec, lw = S.EGO_COLOR, S.EGO_EDGE, 1.5
        else:
            fc, ec, lw = S.OTHER_COLOR, S.OTHER_EDGE, 0.9
        S.obb(ax, a["x"], a["z"], a["yaw"], max(a["l"], 0.6), max(a["w"], 0.4),
              fc, ec, lw=lw, zorder=7 if a["is_ego"] else 6)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim((ext[3], ext[2]) if BG.y_is_down(ds) else (ext[2], ext[3]))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#8a93a0")
        sp.set_linewidth(0.6)
    visible = g[np.ix_((zs >= ext[2]) & (zs <= ext[3]), (xs >= ext[0]) & (xs <= ext[1]))]
    hi = 100.0 * float((visible > 0.5).mean())
    ax.text(0.02, 0.025, i18n.T("$R>0.5$: %.1f%% of view", "$R>0.5$：占视野 %.1f%%") % hi,
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.4,
            color="white", zorder=12, path_effects=S.halo())
    return im


def load_row(spec: str):
    ds, ci = spec.split(":")
    ci = int(ci)
    case = json.load(open(os.path.join(ROOT, "runs/paper/%s.json" % ds)))["cases"][ci]
    fld = json.load(open(os.path.join(ROOT, "runs/paper/field_%s_c%d.json" % (ds, ci))))
    return ds, ci, case, fld


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="highD:0,exiD:0,rounD:0")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "runs/figs"))
    ap.add_argument("--vmax", type=float, default=1.0)
    a = ap.parse_args()
    rows = [load_row(s) for s in a.rows.split(",")]

    for lang in ("zh", "en"):
        S.apply(lang)
        i18n.set_lang(lang)
        fig = plt.figure(figsize=(11.0, 8.6))
        gs = gridspec.GridSpec(len(rows), 4, width_ratios=[1, 1, 1, 0.05],
                               wspace=0.05, hspace=0.12,
                               left=0.075, right=0.945, top=0.845, bottom=0.045)
        im = None
        for r, (ds, ci, case, fld) in enumerate(rows):
            dd = _dirs(ds)
            first_ax = None
            for c, (key, _en, _zh) in enumerate(COLS):
                ax = fig.add_subplot(gs[r, c])
                if first_ax is None:
                    first_ax = ax
                im = draw_panel(ax, ds, case, fld, key, a.vmax, dd)
                ax.text(0.015, 0.985, "(%s%d)" % ("abcdefgh"[r], c + 1),
                        transform=ax.transAxes, ha="left", va="top", fontsize=8.2,
                        fontweight="bold", color="white", zorder=13,
                        path_effects=S.halo(2.0))
                if r == 0:
                    p = ax.get_position()
                    fig.text(0.5 * (p.x0 + p.x1), 0.885,
                             i18n.T(_en, _zh), ha="center", va="bottom",
                             fontsize=8.2, color=S.INK)
            p = first_ax.get_position()
            beh = BEH.get(str(case.get("behavior")), str(case.get("behavior")))
            lab = i18n.T(
                "%s · %s · ego %d\n$t$ = %.1f s, $P_{\\mathrm{hit}}(u_0)$ = %.2f"
                % (ds, case.get("behavior"), int(case["ego"]),
                   float(case["peak_t_s"]), float(case["field"]["p_hit0"])),
                "%s · %s · 主车 %d\n$t$ = %.1f s，$P_{\\mathrm{hit}}(u_0)$ = %.2f"
                % (ds, beh, int(case["ego"]),
                   float(case["peak_t_s"]), float(case["field"]["p_hit0"])))
            fig.text(0.052, 0.5 * (p.y0 + p.y1), lab, ha="center", va="center",
                     rotation=90, fontsize=7.2, color=S.MUTED, linespacing=1.5)
        cax = fig.add_subplot(gs[:, 3])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label(i18n.T("Spatial risk $R(x)$", "空间风险 $R(x)$"),
                     fontsize=7.6, color=S.INK)
        cb.ax.tick_params(labelsize=6.4)
        cb.outline.set_linewidth(0.6)
        fig.suptitle(i18n.T(
            "One estimator, three assumptions about the ego: the first two answer "
            "\"where will others drive\", only the third answers \"where can I no longer escape\"",
            "静止、保持速度与紧急机动三种条件下的空间场"),
            fontsize=9.0, color=S.INK, y=0.975)
        for ext in ("png", "pdf"):
            dst = os.path.join(a.outdir, "fig_field_threeway_%s.%s" % (lang, ext))
            fig.savefig(dst, dpi=300)
            print("saved", dst)
        plt.close(fig)


if __name__ == "__main__":
    main()
