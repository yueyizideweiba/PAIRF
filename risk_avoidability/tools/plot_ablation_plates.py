# -*- coding: utf-8 -*-
"""消融对比图版：同一场景、同一帧，四个臂的**四级相态分区**并排 + 四臂时序。

第一版画的是 R0(x)（自车保持当前动作的接触概率），被证明选错了量：R0 只是风险
表征，不含本方法的核心（在动作集上取 min、再按 1−ε 判四级）。实测共形那一臂与
完整方法的 R0 场几乎重合（|Δ|>0.1 的格点仅 0.2%），图上看不出差别，读者会合理
地得出"提升不明显"。第一版还选了峰值帧，而峰值帧 p_hit0 已饱和到 1.0，四个臂
全判 occurrence——等于主动挑了一个没有差别的时刻。

这一版：

* **铺相态场 φ(x)**：每个格点按 decide_phase 的互斥优先级给出 安全/预警/危险/
  不可证安全。这是方法的最终输出，差别一眼可见。
* **选分歧帧**：由 `tools/ablation_series.py --report` 扫出四臂相态不同的帧。
* **底部一行四臂时序**：p_hit0(t) 四条曲线 + 四条相态带。热力图只是单帧快照，
  时序才是证据——rounD 42 帧里 36 帧四臂相态不全相同。

诚实口径（都写进图注）
* 共形校准那一臂本来就**不该**有明显差别：它换的是有限样本覆盖保证，不换判别力。
  这是本工作已成立的否定性结论，硬把它画得差别很大是不诚实的。
* 匀速基线 p_u 恒为 0，所以 wo_qtp 连未知风险也一并没有，差异不全来自"预测变差"。

用法：python tools/plot_ablation_plates.py --lang both
"""
from pathlib import Path
import argparse
import json
import sys
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, patches
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.viz import background as BG, style as S, i18n  # noqa: E402
from tools.plot_scenario_figs import view_box, VIEW  # noqa: E402

OUT = ROOT / "docs" / "修订图件" / "结构与案例"

ARMS = ["full", "wo_qtp", "wo_conf", "wo_ru"]
ARM_T = {
    "full":    ("Full (ours)", "完整方法"),
    "wo_qtp":  ("w/o QTP (CV prediction)", "移除 QTP（改匀速外推）"),
    "wo_conf": ("w/o conformal calibration", "移除共形校准"),
    "wo_ru":   (r"w/o reachability $r_u$", "移除可达集未知风险 $r_u$"),
}
ARM_NOTE = {
    "full":    ("graded field: most of the map stays certifiable",
                "分级清晰：画面大部分仍可证安全"),
    "wo_qtp":  ("unavoidable region inflates; corridors collapse to one tube",
                "不可证区扩张，走廊塌成单条匀速管道"),
    "wo_conf": ("nearly identical — calibration buys coverage, not separability",
                "几乎不变——校准换的是覆盖保证，不是判别力"),
    "wo_ru":   (r"$r_u{=}p_u$: every cell unavoidable, grading destroyed",
                r"$r_u{=}p_u$：全图不可证，四级分级失效"),
}
SCENE_T = {"rounD": ("rounD roundabout: merging conflict",
                     "rounD 环岛：汇入交织冲突"),
           "inD": ("inD intersection: crossing conflict",
                   "inD 交叉口：横穿冲突")}
PHASES = ("safe", "warning", "danger", "occurrence")
PHASE_T = {"safe": ("Safe", "安全"), "warning": ("Warning", "预警"),
           "danger": ("Danger", "危险"),
           "occurrence": ("Not certifiable", "不可证安全")}
# 用 style.py 已有的相态色，不引入新色系
PH_CMAP = colors.ListedColormap([S.PHASE_COLORS[p] for p in PHASES])

INK = "#202629"
# VIEW 是为三行案例图定的，用在 4 列小格上左右会留黑边
ZOOM = {"rounD": .74, "inD": .84}


def _field(ds, idx, arm):
    p = ROOT / "runs" / "paper" / ("abl_field_%s_%d_%s.json" % (ds, idx, arm))
    return json.loads(p.read_text("utf8"))


def _series(ds, idx):
    p = ROOT / "runs" / "paper" / ("abl_series_%s_%d.json" % (ds, idx))
    return json.loads(p.read_text("utf8")) if p.exists() else None


def _draw_panel(ax, ds, fld, ref):
    """一格俯视图：底图 + 相态分区（+ 完整方法的不可证区轮廓作基准）。"""
    catalog = ROOT / "highD_inD_exiD_rounD" / (ds + "-dataset")
    dd = next(catalog.rglob("%02d_recordingMeta.csv" % fld["recording"])).parent
    img, extent = BG.load(ds, fld["recording"], str(dd))
    if img is None:
        raise FileNotFoundError("底图缺失：" + str(dd))
    ax.imshow(np.asarray(img)[..., :3] * .60, extent=extent, origin="upper", zorder=0)

    g = np.asarray(fld["phase"])
    xlo, xhi, zlo, zhi = fld["extent"]
    dx = (xhi - xlo) / max(g.shape[1] - 1, 1)
    dz = (zhi - zlo) / max(g.shape[0] - 1, 1)
    ax.imshow(g, extent=[xlo - dx / 2, xhi + dx / 2, zlo - dz / 2, zhi + dz / 2],
              origin="lower", cmap=PH_CMAP, vmin=-.5, vmax=3.5,
              interpolation="nearest", alpha=.72, zorder=1)

    # 基准轮廓：完整方法的"不可证安全"区边界。共形那一臂与完整方法几乎重合，
    # 不压这条线读者会以为是重复粘贴的图。
    if ref is not None and fld["arm"] != "full":
        gr = np.asarray(ref["phase"]).astype(float)
        xr = np.linspace(ref["extent"][0], ref["extent"][1], gr.shape[1])
        zr = np.linspace(ref["extent"][2], ref["extent"][3], gr.shape[0])
        if gr.max() > 2.5:
            cs = ax.contour(xr, zr, gr, levels=[2.5], colors="white",
                            linewidths=1.0, linestyles="dashed", zorder=6)
            try:
                cs.set_path_effects(S.halo(1.8))
            except AttributeError:      # matplotlib < 3.8
                for c in cs.collections:
                    c.set_path_effects(S.halo(1.8))

    agents = fld["agents"]
    ego = next(a for a in agents if a["is_ego"])
    x0, x1, y0, y1, _ = view_box(ds, ego, extent)
    z = ZOOM.get(ds, 1.0)
    if z != 1.0:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        x0, x1 = mx - (x1 - x0) * z / 2, mx + (x1 - x0) * z / 2
        y0, y1 = my - (y1 - y0) * z / 2, my + (y1 - y0) * z / 2
    foe = int(fld.get("foe") or -1)

    for a in agents:
        is_foe = int(a["id"]) == foe and not a["is_ego"]
        key = a["is_ego"] or is_foe
        S.obb(ax, a["x"], a["z"], a["yaw"], max(.5, a["l"]), max(.4, a["w"]),
              "#ffce59" if a["is_ego"] else ("#f09a63" if is_foe else "#cfe0ea"),
              "#1f2b33", .85 if key else .62, zorder=12 if key else 10)
        if not key or not (x0 < a["x"] < x1 and y0 < a["z"] < y1):
            continue
        lab = (i18n.T("Ego ", "主车 ") if a["is_ego"]
               else i18n.T("Target ", "对象 ")) + str(a["id"])
        span = abs(y1 - y0)
        near_top = ((y1 - a["z"]) / span < .13 if y1 > y0
                    else (a["z"] - y1) / span < .13)
        dy, va = (-5.0, "top") if near_top else (4.2, "bottom")
        if BG.y_is_down(ds):
            dy, va = (5.0, "bottom") if near_top else (-4.2, "top")
        t = ax.annotate(lab, (a["x"], a["z"]), xytext=(0, dy),
                        textcoords="offset points", ha="center", va=va,
                        color="white", clip_on=True, zorder=16,
                        fontsize=6.6, weight="bold")
        t.set_path_effects(S.halo(1.5))
    ax.set(xlim=(x0, x1), ylim=(y1, y0) if BG.y_is_down(ds) else (y0, y1),
           xticks=[], yticks=[])
    ax.set_aspect("equal", adjustable="box")


def _badge(ax, lines):
    ax.text(.982, .035, "\n".join(lines), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.3, color="#13181a", zorder=30,
            linespacing=1.34,
            bbox=dict(boxstyle="square,pad=.26", fc="white", ec="#9aa4a8",
                      lw=.5, alpha=.92))


def _wrap_note(txt, col_in, lang):
    """按列宽折行。中文全角宽≈字号磅值，英文约半宽。

    `$r_u$` 这类数学段不能被劈开——劈开后 mathtext 失效，LaTeX 源码会直接印在
    图上。这里用 `textwrap` 的 break_on_hyphens=False 并把数学段当整词处理。
    """
    per = 1.02 if lang == "zh" else .53
    n = max(12, int((col_in - .12) * 72 / (6.8 * per)))
    parts = textwrap.wrap(txt, n, break_long_words=False,
                          break_on_hyphens=False)
    return parts[:2] if parts else [txt]


def _short(arm):
    """臂名的短标签：去掉括号里的补充说明，否则相态带左侧标签会互相挤。"""
    return i18n.T(*ARM_T[arm]).split("（")[0].split(" (")[0].strip()


def _draw_series(ax, axs, doc, mark_t):
    """上：四臂 p_hit0(t) 曲线；下：四条相态带（独立子图，避免与图例/轴标签打架）。"""
    rows = doc["rows"]
    t = np.asarray([r["t_s"] for r in rows], dtype=float)
    cols = {"full": S.ACCENT, "wo_qtp": S.ACCENT2,
            "wo_conf": S.ACCENT3, "wo_ru": S.ACCENT4}
    for arm in ARMS:
        ax.plot(t, [r["p_hit0"][arm] for r in rows], color=cols[arm],
                lw=2.0 if arm == "full" else 1.25,
                ls="-" if arm in ("full", "wo_ru") else (0, (3.2, 1.6)),
                zorder=6 if arm == "full" else 5, label=_short(arm))
    ax.plot(t, [r["eps"] for r in rows], color="#6b7378", lw=1.0,
            ls=(0, (1.2, 1.4)), zorder=4, label=r"$\varepsilon(t)$")
    for a in (ax, axs):
        a.axvline(mark_t, color=INK, lw=.9, alpha=.55, zorder=7)
    # 这条标注会压在 wo_ru 的高位曲线上，加白描边才读得清
    _an = ax.annotate(i18n.T("frame shown above", "上方热力图所在帧"),
                      (mark_t, 1.09), xytext=(4, 0), textcoords="offset points",
                      fontsize=6.6, color=INK, ha="left", va="top", zorder=9)
    _an.set_path_effects(S.halo(2.2, fg="white"))
    ax.set_ylim(-0.02, 1.10)
    ax.set_xlim(t.min(), t.max())
    ax.set_ylabel(r"$P_{hit}(u_0)$", labelpad=3)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    S.tidy(ax, grid_axis="y")
    ax.tick_params(labelsize=7.2, pad=1, labelbottom=False)
    ax.legend(loc="upper center", fontsize=6.8, frameon=False, ncol=5,
              handlelength=1.6, handletextpad=.4, columnspacing=1.8,
              bbox_to_anchor=(.5, 1.26), borderaxespad=0)

    # 相态带：4×N 索引矩阵，一次 imshow 画完，行间留白由 axes 高度控制
    M = np.asarray([[PHASES.index(r["phase"][arm]) for r in rows]
                    for arm in ARMS])
    dt = (t.max() - t.min()) / max(len(t) - 1, 1)
    axs.imshow(M, aspect="auto", cmap=PH_CMAP, vmin=-.5, vmax=3.5,
               interpolation="nearest", zorder=2,
               extent=[t.min() - dt / 2, t.max() + dt / 2, len(ARMS) - .5, -.5])
    axs.set_xlim(t.min(), t.max())
    axs.set_yticks(range(len(ARMS)))
    axs.set_yticklabels([_short(a) for a in ARMS], fontsize=6.6)
    axs.set_xlabel(i18n.T("time / s", "时间 / s"), labelpad=1)
    axs.xaxis.set_major_locator(MaxNLocator(7))
    axs.tick_params(labelsize=7.2, pad=2, length=2)
    for sp in axs.spines.values():
        sp.set_linewidth(.5)
        sp.set_color("#9aa4a8")
    # 每臂右侧标注 occurrence 帧数——曲线看趋势，数字给证据
    for k, arm in enumerate(ARMS):
        n = int((M[k] == 3).sum())
        axs.annotate(i18n.T("%d/%d not cert.", "不可证 %d/%d") % (n, M.shape[1]),
                     (1.0, k), xycoords=("axes fraction", "data"),
                     xytext=(5, 0), textcoords="offset points",
                     fontsize=6.4, ha="left", va="center", color="#4b5459",
                     annotation_clip=False)


def _caption(ds_list):
    """图注一律用 Unicode 数学符号，不用 mathtext。

    `textwrap.wrap` 会从中间劈开 `$...$`，折行后 mathtext 解析直接抛
    `Unknown symbol: \\le`（或把 LaTeX 源码原样印在图上）。短标题里的 `$r_u$`
    不折行所以无妨，长图注一律走 Unicode。
    """
    return i18n.T(
        "Fig. Ablation of the risk model, shown as the four-level phase field. "
        "Each cell is coloured by the phase the solver would return if the ego "
        "were placed there: safe (P_hit(u0) ≤ ε), warning (a comfortable action "
        "certifies safety), danger (only an emergency action does), not "
        "certifiable (none does). The threshold ε and the action set are held "
        "fixed across arms, so the only variable is the risk model. The white "
        "dashed line repeats the full method's not-certifiable boundary. Bottom "
        "row: P_hit(u0) over the whole window for all four arms, with one phase "
        "strip each. Two honest caveats: conformal calibration is expected to "
        "look almost identical here — it buys finite-sample coverage, not "
        "separability — and the constant-velocity baseline reports p_u = 0, so "
        "that arm carries no out-of-mode mass at all, meaning its difference is "
        "not purely a prediction-accuracy effect.",
        "图  风险模型的消融对比，铺的是四级相态场。每个格点按"
        "「如果自车位于此处，求解器会给出哪一级」着色：安全（P_hit(u0) ≤ ε）、"
        "预警（存在舒适动作可证安全）、危险（仅紧急动作可证）、"
        "不可证安全（无任何动作可证）。阈值 ε 与动作集在四臂间固定，"
        "唯一变量是风险模型；白色虚线重复画出完整方法的不可证区边界。底行为整段"
        "窗口的 P_hit(u0) 四臂曲线，下方四条相态带一一对应。两点需如实说明："
        "共形校准在这里本就应当几乎看不出差别——它换的是有限样本覆盖保证而非判别力；"
        "匀速基线报 p_u = 0，该臂连模态外质量也一并没有，其差异并非纯粹来自预测精度。")


def plate(scenes, lang):
    S.apply(lang)
    i18n.set_lang(lang)
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 8.4,
                         "axes.unicode_minus": False})

    FIGW, L, R, WS = 12.0, .062, .975, .030
    ncol, nrow = len(ARMS), len(scenes)
    col_frac = (R - L) / (ncol + (ncol - 1) * WS)
    col_in = col_frac * FIGW
    rows = [(ds, idx, {a: _field(ds, idx, a) for a in ARMS}, _series(ds, idx))
            for ds, idx in scenes]
    map_ins = [min(col_in * VIEW[ds]["h"] / VIEW[ds]["w"], 2.5) for ds, _, _, _ in rows]

    wrapped = textwrap.wrap(_caption([d for d, _ in scenes]),
                            int((FIGW - .9) * 72 / (7.2 * (1.02 if lang == "zh" else .52))))
    note_ls = max(len(_wrap_note(i18n.T(*ARM_NOTE[a]), col_in, lang))
                  for a in ARMS)
    head_in, gap_in = .34, .30
    sub_in = .40 + note_ls * .125
    ser_in = 2.05                       # 曲线区 + 相态带 + 图例/轴标签留白
    legend_in, cap_in = .30, len(wrapped) * .125 + .20
    foot_in = legend_in + cap_in
    row_in = [m + sub_in for m in map_ins]
    FIGH = head_in + sum(row_in) + gap_in * (nrow - 1) + gap_in + ser_in + foot_in
    fig = plt.figure(figsize=(FIGW, FIGH), facecolor="white")

    top = FIGH - head_in
    for r, ((ds, idx, f, _ser), m_in) in enumerate(zip(rows, map_ins)):
        top_r = top - sum(row_in[:r]) - gap_in * r
        fld0 = f["full"]
        fig.text(L, (top_r + .06) / FIGH,
                 "(%s) %s　frame %d (t=%.1f s)，ε=%.3f" % (
                     "abcd"[r], i18n.T(*SCENE_T.get(ds, (ds, ds))),
                     fld0["frame"], fld0["t_s"], fld0["epsilon_eff"])
                 if lang == "zh" else
                 "(%s) %s — frame %d (t=%.1f s), $\\varepsilon$=%.3f" % (
                     "abcd"[r], i18n.T(*SCENE_T.get(ds, (ds, ds))),
                     fld0["frame"], fld0["t_s"], fld0["epsilon_eff"]),
                 fontsize=9.2, weight="bold", color=INK, va="bottom")
        for c_i, arm in enumerate(ARMS):
            x = L + c_i * col_frac * (1 + WS)
            ax = fig.add_axes([x, (top_r - m_in) / FIGH, col_frac, m_in / FIGH])
            _draw_panel(ax, ds, f[arm], f["full"])
            fd = f[arm]
            sv = fd["solver"]
            occ = fd["phase_frac"]["occurrence"]
            bl = [i18n.T("ego: %s", "主车判决：%s")
                  % i18n.T(*PHASE_T[sv["phase"]]),
                  i18n.T("$A_c$=%.2f  $A_e$=%.2f", "$A_c$=%.2f  $A_e$=%.2f")
                  % (sv["a_c"], sv["a_e"]),
                  i18n.T("not-certifiable area %.0f%%", "不可证面积 %.0f%%")
                  % (100 * occ)]
            _badge(ax, bl)
            tag = "(%s-%d)" % ("abcd"[r], c_i + 1)
            fig.text(x + col_frac / 2, (top_r - m_in - .19) / FIGH,
                     "%s %s" % (tag, i18n.T(*ARM_T[arm])), fontsize=8.0,
                     ha="center", va="top", color=INK, weight="bold")
            # 注脚必须按列宽折行：英文比中文长一倍，写死会与相邻列撞在一起
            for q, ln in enumerate(_wrap_note(i18n.T(*ARM_NOTE[arm]),
                                              col_in, lang)):
                fig.text(x + col_frac / 2,
                         (top_r - m_in - .335 - q * .125) / FIGH, ln,
                         fontsize=6.8, ha="center", va="top", color="#5d666b")

    # ---- 时序行（只画第一个场景，版面上一行足矣；两个场景都要就改成并排）
    ser_top = top - sum(row_in) - gap_in * (nrow - 1) - gap_in
    doc = rows[0][3]
    if doc is not None:
        PL, PR = L + .058, R - .060       # 给左侧臂名与右侧计数留出位置
        strip_in = .46
        base = foot_in + .40
        axs = fig.add_axes([PL, base / FIGH, PR - PL, strip_in / FIGH])
        axc = fig.add_axes([PL, (base + strip_in + .06) / FIGH, PR - PL,
                            (ser_in - strip_in - .78) / FIGH])
        _draw_series(axc, axs, doc, rows[0][2]["full"]["t_s"])
        n_all = len(doc["rows"])
        n_div = sum(1 for r in doc["rows"]
                    if len({r["phase"][k] for k in ARMS}) > 1)
        fig.text(L, (ser_top - .02) / FIGH,
                 "(%s) " % "abcd"[nrow] +
                 i18n.T("four-arm time series on the %s case above — the four "
                        "arms disagree on %d of %d frames",
                        "上方 %s 案例的四臂时序——%d/%d 帧四臂相态不全相同")
                 % (rows[0][0], n_div, n_all),
                 fontsize=9.2, weight="bold", color=INK, va="top")

    # ---- 相态图例
    handles = [patches.Patch(facecolor=S.PHASE_COLORS[p], edgecolor="none",
                             label=i18n.T(*PHASE_T[p])) for p in PHASES]
    handles.append(Line2D([0], [0], color="white", lw=1.0, ls="--",
                          path_effects=S.halo(1.8),
                          label=i18n.T("full method's not-certifiable boundary",
                                       "完整方法的不可证区边界")))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7.4,
               frameon=False, handlelength=1.5, handletextpad=.5,
               columnspacing=1.6,
               bbox_to_anchor=(.5, (cap_in - .04) / FIGH))

    for k, ln in enumerate(wrapped):
        fig.text(L, (cap_in - .20 - k * .125) / FIGH, ln, fontsize=7.2,
                 color=INK, va="top")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="both", choices=["en", "zh", "both"])
    ap.add_argument("--name", default="消融对比_相态场")
    a = ap.parse_args()
    scenes = [("rounD", 1), ("inD", 1)]
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in (["en", "zh"] if a.lang == "both" else [a.lang]):
        fig = plate(scenes, lang)
        p = OUT / ("%s_%s.png" % (a.name, lang))
        fig.savefig(p, dpi=300, facecolor="white")
        fig.savefig(p.with_suffix(".pdf"), facecolor="white")
        plt.close(fig)
        print("写出", p)


if __name__ == "__main__":
    main()
