# -*- coding: utf-8 -*-
"""四数据集的「三列案例」图版（取代 plot_revised_plates.scenario）。

相对旧版改了什么、为什么
------------------------
旧版每张图三列都挑"风险曲线好看"的窗口（峰值高、波动大），标题直接写"不可规避"，
主曲线画的是 `p_hit0` —— 保持动作的接触概率，热力图是把自车**冻结**在格点上算的
R_static。于是整张图最醒目的两个元素恰恰都是"不允许自车动"的量，看不出本方法
相对纯风险场的任何差别；而"不可规避"的标题配上一条平安错开的真实轨迹，自相矛盾。

现在：

1. **选例**按 `tools/gt_gap.cv_ttc`（等速外推下车身何时真正重叠）分三层：
   真实冲突 / 中等 / 无冲突对照。最小间距只作辅助标注——它分不清"并行超越"
   与"正面逼近"（highD 908 与 17 m 长挂车间距仅 0.79 m，却是横向错开 3 m 的超越）。
2. **第 1 行**铺不动作场 R0(x)，**第 2 行**铺可保证场 A(x)=min_u P_hit(x,u)，
   同一色标。两行之差就是"可规避余量"，这是本方法区别于风险场的核心证据。
3. **第 3 行**画两条曲线：p_hit0(t)（不动作）与 A(t)=min(p_hit0, 1−a_e)（允许任选
   机动、也允许不动），并标出真实最近接近时刻与 1−ε(t) 判决阈值。
   A(t) 取 min 是因为 u0 不属于 U_e，存在"紧急机动反而更险"的帧，直接画 1−a_e
   会出现比不动作场还高的"可保证"曲线。
4. **文案**：occurrence 写成"不可证安全"而不是"不可规避"，每列标题注明真实结局
   （最小间距多少、是否发生碰撞），把判据语义与事实结局分开。
"""
from pathlib import Path
import json
import sys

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
from tools.plot_scenario_figs import (draw_action_fan, tr_behavior, view_box,
                                      VIEW)  # noqa: E402

OUT = ROOT / "docs" / "修订图件" / "结构与案例"
S.apply("zh")
i18n.set_lang("zh")
plt.rcParams.update({"svg.fonttype": "none", "font.size": 9,
                     "axes.unicode_minus": False})

INK = "#202629"
# occurrence 的中文：判据说的是"找不到可证安全的动作"，不是"一定撞"。
PHASE = {"safe": "安全", "warning": "预警", "danger": "危险",
         "occurrence": "不可证安全", "impact": "已接触"}
HEAT = colors.LinearSegmentedColormap.from_list("contact", [
    (0, (.09, .06, .17, 0)), (.035, (.15, .12, .37, .22)),
    (.16, (.17, .29, .68, .66)), (.33, (.08, .61, .79, .84)),
    (.55, (.24, .77, .56, .89)), (.72, (1, .85, .22, .91)),
    (.87, (1, .45, .07, .96)), (1, (.73, .08, .045, .97))])

C_U0 = "#a8432f"        # 不动作
C_AV = "#1d6b8f"        # 可保证
C_EPS = "#6b7378"       # 判决阈值


def load(ds):
    return json.loads((ROOT / "runs" / "paper" / (ds + "_gt.json")).read_text("utf8"))


def publish(fig, name, vector=False):
    OUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT / (name + ".png"), dpi=300, facecolor="white")
    if vector:
        fig.savefig(OUT / (name + ".svg"), facecolor="white")
    plt.close(fig)


def guaranteed(series):
    """A(t) = min(p_hit0, 1−a_e)：允许任选紧急机动，**也允许不动**。

    `a_e = 1 − min_{u∈U_e} P_hit` 不含 u0，实测存在 p_hit0 < 1−a_e 的帧（紧急机动
    反而比保持更险）。直接画 1−a_e 会出现高于"不动作"的"可保证"曲线，图会自相矛盾。
    """
    return [min(float(s["p_hit0"]), 1.0 - float(s["a_e"])) for s in series]


def _field(ds, idx):
    p = ROOT / "runs" / "paper" / ("plate_field_%s_%d.json" % (ds, idx))
    return json.loads(p.read_text("utf8")) if p.exists() else None


def _wrap(txt, figw, fs):
    """按画幅宽度折行（中文全角宽≈字号磅值）；一行写死会被右边缘直接截掉。"""
    import textwrap
    return textwrap.wrap(txt, max(20, int((figw - 1.0) * 72 / (fs * 1.02))))


def _line_in(fs):
    return fs * 1.52 / 72.0


def _footer(fig, figh, lines, base_in, fs, color, bold):
    """从 base_in（距底部英寸）起自下而上写若干行，返回占用高度（英寸）。"""
    for k, ln in enumerate(reversed(lines)):
        fig.text(.072, (base_in + k * _line_in(fs)) / figh, ln, fontsize=fs,
                 color=color, weight=("bold" if bold else "normal"))
    return len(lines) * _line_in(fs)


def _badge(ax, txt):
    """把该格的关键数字直接写在图上——否则读者看两张相似的热力图说不出差别。"""
    ax.text(.985, .04, txt, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.6, color="#13181a", zorder=30,
            bbox=dict(boxstyle="square,pad=.28", fc="white", ec="#9aa4a8",
                      lw=.5, alpha=.90))


def _draw_fan_clean(ax, act):
    """只画**代表性**候选动作，不是全部 28 条。

    旧版把 U_c∪U_e 全画出来，在深色底图上糊成一团毛刺，既不好看也读不出信息。
    这里每个动作类别（制动/左转/右转/联合）只留 p_hit 最小的一条，并按是否可证着色。
    """
    eps = float(act["epsilon_eff"])
    items = [a for a in act["items"] if a["action_id"] != "u0"]
    best = {}
    for a in items:
        k = a["kind"]
        if k not in best or a["p_hit"] < best[k]["p_hit"]:
            best[k] = a
    for a in sorted(best.values(), key=lambda x: x["p_hit"]):
        xy = np.asarray(a["xy"], dtype=float)
        ok = a["p_hit"] <= eps + 1e-12
        ln, = ax.plot(xy[:, 0], xy[:, 1], color=("#2ecf8f" if ok else "#ff6b5e"),
                      lw=1.5, ls="-", zorder=7, solid_capstyle="round")
        ln.set_path_effects(S.halo(2.2))
        ax.plot(xy[-1:, 0], xy[-1:, 1], marker="o", ms=3.0, mew=0,
                color=("#2ecf8f" if ok else "#ff6b5e"), zorder=8)
    u0 = next((a for a in act["items"] if a["action_id"] == "u0"), None)
    if u0 is not None:
        xy = np.asarray(u0["xy"], dtype=float)
        ln, = ax.plot(xy[:, 0], xy[:, 1], color="#ffd166", lw=1.35,
                      ls=(0, (1.4, 1.5)), zorder=9)
        ln.set_path_effects(S.halo(2.2))


def _draw_map(ax, ds, case, fld, key, show_fan):
    """一格俯视图：底图 + 指定的场 + 车辆（+ 可选动作扇面）。"""
    catalog = ROOT / "highD_inD_exiD_rounD" / (ds + "-dataset")
    dd = next(catalog.rglob("%02d_recordingMeta.csv" % case["recording"])).parent
    img, extent = BG.load(ds, case["recording"], str(dd))
    if img is None:
        raise FileNotFoundError(str(dd))
    ax.imshow(np.asarray(img)[..., :3] * .56, extent=extent, origin="upper", zorder=0)

    if fld is not None:
        g = np.asarray(fld[key])
        xlo, xhi, zlo, zhi = fld["extent"]
        dx = (xhi - xlo) / max(g.shape[1] - 1, 1)
        dz = (zhi - zlo) / max(g.shape[0] - 1, 1)
        ax.imshow(g, extent=[xlo - dx / 2, xhi + dx / 2, zlo - dz / 2, zhi + dz / 2],
                  origin="lower", cmap=HEAT, vmin=0, vmax=1, interpolation="bicubic",
                  interpolation_stage="data", alpha=.88, zorder=1)

    act = next(a for a in case["actions"] if a["frame"] == case["peak_frame"])
    agents = act.get("agents", case["agents"])
    ego = next(a for a in agents if a["is_ego"])
    x0, x1, y0, y1, _ = view_box(ds, ego, extent)
    foe = int(case.get("gt_gap_other") or -1)

    if show_fan:
        _draw_fan_clean(ax, act)

    for a in agents:
        is_foe = int(a["id"]) == foe and not a["is_ego"]
        S.obb(ax, a["x"], a["z"], a["yaw"], max(.5, a["l"]), max(.4, a["w"]),
              "#ffce59" if a["is_ego"] else ("#f09a63" if is_foe else "#a4c7dd"),
              "#1f2b33", .62 if (a["is_ego"] or is_foe) else .5,
              zorder=12 if (a["is_ego"] or is_foe) else 10)
        # 车号必须标：不标的话读者无从知道"最小间距"说的是哪两辆车
        if x0 < a["x"] < x1 and y0 < a["z"] < y1:
            lab = str(a["id"])
            if a["is_ego"]:
                lab = "主车 " + lab
            elif is_foe:
                lab = "对象 " + lab
            # 贴近取景框上/下边缘时把标签翻到车的另一侧，否则会被裁掉
            span = abs(y1 - y0)
            near_top = (y1 - a["z"]) / span < .11 if y1 > y0 else (a["z"] - y1) / span < .11
            dy, va = (-5.0, "top") if near_top else (4.2, "bottom")
            if BG.y_is_down(ds):
                dy, va = (5.0, "bottom") if near_top else (-4.2, "top")
            t = ax.annotate(lab, (a["x"], a["z"]), xytext=(0, dy),
                            textcoords="offset points", ha="center", va=va,
                            color="white", clip_on=True, zorder=16,
                            fontsize=7.4 if (a["is_ego"] or is_foe) else 6.3,
                            weight="bold" if (a["is_ego"] or is_foe) else "normal")
            t.set_path_effects(S.halo(1.5))
    ax.set(xlim=(x0, x1), ylim=(y1, y0) if BG.y_is_down(ds) else (y0, y1),
           xticks=[], yticks=[])
    ax.set_aspect("equal", adjustable="box")
    return ego, (x0, x1, y0, y1)


TIER_NAME = {"真实冲突": "强交互", "中等": "中等交互", "近距并行": "中等交互",
             "无冲突对照": "弱交互对照"}


def _draw_tracks(ax, ds, case, first_col):
    """④各车轨迹：主车与冲突对象加粗标号，其余作背景；标出最近接近位置。

    这一行是旧版有、上一轮被我删掉的——没有它，读者只看热力图无法判断两车到底
    是谁在往哪走、"最小间距"发生在轨迹的哪一段。
    """
    foe = int(case.get("gt_gap_other") or -1)
    ego_id = int(case["ego"])
    tracks = case["tracks"]
    order = sorted(tracks, key=lambda k: (int(k) != ego_id, int(k) != foe, int(k)))
    for key in order:
        tid = int(key)
        xy = np.asarray(tracks[key], dtype=float)
        if xy.size == 0:
            continue
        main = tid in (ego_id, foe)
        col = "#c8862b" if tid == ego_id else ("#b4452f" if tid == foe else "#9fb0b8")
        ax.plot(xy[:, 1], xy[:, 2], color=col, lw=1.9 if main else .85,
                alpha=1.0 if main else .60, zorder=5 if main else 3,
                label=("主车 %d" % tid) if tid == ego_id else
                      (("对象 %d" % tid) if tid == foe else None))
    # 最近接近时刻的两车位置
    gf = int(case.get("gt_gap_frame") or -1)
    for tid, col in ((ego_id, "#c8862b"), (foe, "#b4452f")):
        xy = np.asarray(tracks.get(str(tid)) or [], dtype=float)
        if xy.size == 0:
            continue
        k = int(np.argmin(np.abs(xy[:, 0] - gf)))
        ax.scatter(xy[k, 1], xy[k, 2], s=34, c=col, edgecolors="white",
                   lw=.7, zorder=9)
    ax.set_xlabel("X / m", labelpad=1)
    if first_col:
        ax.set_ylabel("Y / m")
    if ds in ("inD", "rounD"):
        ax.set_aspect("equal", adjustable="datalim")
    else:
        lo, hi = ax.get_ylim()
        span = max(hi - lo, 24.0 if ds == "highD" else 30.0)
        mid = (lo + hi) / 2
        ax.set_ylim(mid - span / 2, mid + span / 2)
    if ds == "highD":
        ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    S.tidy(ax, grid_axis="both")
    ax.tick_params(labelsize=7.6, pad=1)
    ax.legend(loc="best", fontsize=6.8, frameon=False, handlelength=1.2,
              handletextpad=.3, labelspacing=.2)


def _headline(case):
    """副标题两行：真实结局（纵/横分解）+ 等速外推结论。

    不再把 SAT 最小间距当主数字。实测 exiD 148 的 0.07 m 完全误导——分解后是
    纵向 11.1 m、横向 2.9 m（相邻车道），那 0.07 m 只是 ego 前角与一辆 17.6 m 长、
    标注宽 3.4 m（超法定上限、含后视镜）且压线行驶的挂车后角之间的斜对角距离。
    """
    b = case.get("gap_breakdown") or {}
    foe = case.get("gt_gap_other")
    if b:
        fact = ("与 %s 最近时：纵向 %.1f m、横向 %.1f m（横向余量 %.2f m），未发生碰撞"
                % (foe, abs(b["d_long"]), abs(b["d_lat"]), b["lat_clearance"]))
    else:
        fact = "与 %s 最小间距 %.2f m，未发生碰撞" % (foe, float(case["gt_gap_m"]))
    ttc = case.get("cv_ttc_s")
    conf = ("等速外推 %.1f s 后车身重叠" % float(ttc)) if ttc else "等速外推始终不重叠"
    return fact, conf


def plate(ds):
    doc = load(ds)
    cases = doc["cases"]
    # 地图用 set_aspect("equal")，行高必须按取景框宽高比算，否则 highD（140×33）
    # 会压成一条线而 rounD（112×80）会在行间留大片空白。
    FIGW, L, R, WS = 11.6, .072, .948, .16
    v = VIEW.get(ds, dict(w=120.0, h=80.0))
    col_in = (R - L) * FIGW / (3 + 2 * WS)
    # 不要给 map_in 设下限：highD 取景框 140×33，等比例后就该是一条 0.7 in 的扁带。
    # 强行抬高只会让地图浮在空行中央，上下各留一大片空白。
    map_in = min(col_in * v["h"] / v["w"], 3.1)
    curve_in, track_in = 1.85, 1.95
    _fact_ls = max(len(_wrap(_headline(c)[0], col_in + 1.0, 8.0)) for c in cases)
    head_in = 1.08 + _fact_ls * _line_in(8.0)
    hs_in = .34 if map_in < 1.2 else .42

    # ---- 底部文案先排版，再据此反推 foot_in，避免图例被长脚注压住
    p0s = [max(s_["p_hit0"] for s_ in c["series"]) for c in cases]
    avs = [max(guaranteed(c["series"])) for c in cases]
    areas = []
    for j in range(len(cases)):
        f = _field(ds, j)
        areas.append(0.0 if f is None else
                     int((np.asarray(f["R0"]) > .5).sum()) * float(f["res_m"]) ** 2)
    lead_txt = ""
    if len(areas) == 3:
        lead_txt = ("看点：各列峰值接触概率从「不动作」到「允许机动」依次为 "
                    "%.2f→%.2f、%.2f→%.2f、%.2f→%.2f。有落差处即「虽险但可证躲得开」，"
                    "这段落差正是本方法相对占据型风险场（①，高风险面积 %.0f／%.0f／%.0f m²）"
                    "多出的信息；落差为零处是方法的保守侧——给定动作集与预测不确定性下"
                    "无法出具安全证明，而真实驾驶员仍避开了。"
                    % (p0s[0], avs[0], p0s[1], avs[1], p0s[2], avs[2],
                       areas[0], areas[1], areas[2]))
    note_txt = ("①②同一色标。①把自车冻结在格点上（等价于常见的占据型风险场），"
                "②允许自车在该格点执行紧急动作集中的任一动作后取最优，两者之差即可规避余量；"
                "第②行叠候选动作扇面（绿=可证，红=超限）。相态按 1−ε(t) 判决，"
                "“不可证安全”指找不到可证动作，不等于必然碰撞——本图各例真实轨迹均未发生碰撞。")
    FS_LEAD, FS_NOTE = 8.0, 7.4
    lead_ls = _wrap(lead_txt, FIGW, FS_LEAD) if lead_txt else []
    note_ls = _wrap(note_txt, FIGW, FS_NOTE)
    note_in = len(note_ls) * _line_in(FS_NOTE)
    lead_in = len(lead_ls) * _line_in(FS_LEAD)
    legend_in = .34
    foot_in = .12 + note_in + .10 + lead_in + .16 + legend_in + .30
    figh = 2 * map_in + curve_in + track_in + 3 * hs_in + head_in + foot_in
    fig = plt.figure(figsize=(FIGW, figh))
    grid = fig.add_gridspec(
        4, 3, left=L, right=R,
        top=1 - head_in / figh, bottom=foot_in / figh,
        height_ratios=[map_in, map_in, curve_in, track_in], wspace=WS,
        hspace=hs_in / ((2 * map_in + curve_in + track_in) / 4))

    for j, c in enumerate(cases):
        fld = _field(ds, j)
        pos = grid[0, j].get_position(fig)
        mid = (pos.x0 + pos.x1) / 2

        ax0 = fig.add_subplot(grid[0, j])
        ax1 = fig.add_subplot(grid[1, j])
        ego, _ = _draw_map(ax0, ds, c, fld, "R0", False)
        _draw_map(ax1, ds, c, fld, "A", True)
        if fld is not None:
            R0 = np.asarray(fld["R0"])
            A = np.asarray(fld["A"])
            hi = int((R0 > .5).sum())
            cell = float(fld["res_m"]) ** 2
            lo = int((A > .5).sum())
            if hi == 0:
                # 本来就没有高风险区时写 "−100%" 会把"无风险"说成"方法消除了风险"
                _badge(ax0, "无高风险区")
                _badge(ax1, "无高风险区")
            else:
                _badge(ax0, "高风险区 %.0f m²" % (hi * cell))
                _badge(ax1, "缩至 %.0f m²（−%.0f%%）"
                       % (lo * cell, 100 * (1 - lo / hi)))

        fact, conf = _headline(c)
        col_w_in = col_in
        tier = TIER_NAME.get(c["tier"], c["tier"])
        fig.text(mid, 1 - .50 / figh, "(%s) %s · 主车 %d" % ("abc"[j], tier, ego["id"]),
                 ha="center", weight="bold", fontsize=12.4)
        fig.text(mid, 1 - .78 / figh, "%s｜录像 %02d｜%s" % (tr_behavior(c["behavior"]),
                                                 c["recording"], conf),
                 ha="center", fontsize=8.6)
        # 这行很长，必须按**列宽**折行；整行写死会横跨三列互相压字
        for k, ln in enumerate(_wrap(fact, col_w_in + 1.0, 8.0)):
            fig.text(mid, 1 - (1.00 + k * _line_in(8.0)) / figh, ln,
                     ha="center", fontsize=8.0, color="#5a6469")

        # ---- 风险曲线
        a = fig.add_subplot(grid[2, j])
        ser = c["series"]
        t = np.array([s["t_s"] for s in ser])
        p0 = np.array([s["p_hit0"] for s in ser])
        av = np.array(guaranteed(ser))
        eps = np.array([s["epsilon_eff"] for s in ser])

        a.fill_between(t, av, p0, color="#cfdce4", lw=0, zorder=2,
                       label="可规避余量")
        a.plot(t, p0, color=C_U0, lw=1.6, zorder=4)
        a.plot(t, av, color=C_AV, lw=1.6, zorder=5)
        a.plot(t, eps, color=C_EPS, lw=.95, ls=(0, (3.4, 2.0)), zorder=3)

        # 真实最近接近时刻
        gt = float(c["gt_gap_t_s"])
        if t[0] <= gt <= t[-1]:
            a.axvline(gt, color="#3d464a", lw=.85, ls=(0, (1.2, 1.6)), zorder=6)
            _b = c.get("gap_breakdown") or {}
            _lab = ("最近接近 横向%.1fm" % abs(_b["d_lat"])) if _b else \
                   ("最近 %.2f m" % float(c["gt_gap_m"]))
            a.annotate(_lab, (gt, 1.04),
                       xytext=(2.5, 0), textcoords="offset points",
                       fontsize=7.0, color="#3d464a", ha="left", va="top", zorder=7)

        a.set(xlim=(t[0], t[-1]), ylim=(0, 1.10), yticks=[0, .5, 1],
              xlabel="时间 / s")
        if j == 0:
            a.set_ylabel("接触概率")
        S.tidy(a)
        a.tick_params(labelsize=8, pad=1)
        for i, s in enumerate(ser):
            nt = t[i + 1] if i + 1 < len(t) else t[-1]
            a.axvspan(t[i], nt, ymin=0, ymax=.042,
                      fc=S.PHASE_COLORS.get(s["phase"], "#60656a"), ec="none", zorder=8)

        _draw_tracks(fig.add_subplot(grid[3, j]), ds, c, j == 0)

    fig.text(.072, 1 - .09 / figh, {"highD": "highD · 高速公路", "exiD": "exiD · 高速匝道",
                          "inD": "inD · 城市交叉口", "rounD": "rounD · 环岛"}[ds],
             ha="left", va="top", weight="bold", fontsize=13.5, color="#39454a")

    # 行标（左侧）
    rows = [(head_in + map_in / 2, "①不动作场 $R_0(x)$"),
            (head_in + map_in + hs_in + map_in / 2, "②可保证场 $A(x)$"),
            (head_in + 2 * (map_in + hs_in) + curve_in / 2, "③风险时序"),
            (head_in + 2 * (map_in + hs_in) + curve_in + hs_in + track_in / 2,
             "④各车轨迹")]
    for top_in, txt in rows:
        fig.text(.013, 1 - top_in / figh, txt, rotation=90, va="center",
                 ha="center", fontsize=9.4, color="#445156")

    bar_h = map_in * .78
    bar = fig.add_axes([.956, 1 - (head_in + map_in * .9) / figh,
                        .0085, bar_h / figh])
    fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap=HEAT),
                 cax=bar, ticks=[0, .5, 1])
    bar.tick_params(labelsize=6.6, pad=1.5)
    bar.set_title("接触\n概率", fontsize=6.8, pad=4, color="#445156")

    # 自底向上：图注 → 看点 → 图例
    y_note = .12
    _footer(fig, figh, note_ls, y_note, FS_NOTE, "#5a6469", False)
    y_lead = y_note + note_in + .10
    if lead_ls:
        _footer(fig, figh, lead_ls, y_lead, FS_LEAD, "#2f3a3e", True)
    y_leg = (y_lead + lead_in + .16) / figh

    fig.legend(handles=[
        Line2D([], [], color=C_U0, lw=1.6, label="$p_{hit}(u_0)$ 不动作"),
        Line2D([], [], color=C_AV, lw=1.6, label=r"$A=\min_u P_{hit}(u)$ 可保证"),
        patches.Patch(fc="#cfdce4", ec="none", label="可规避余量"),
        Line2D([], [], color=C_EPS, lw=1.0, ls=(0, (3.4, 2.0)),
               label=r"判决阈值 $\varepsilon(t)$"),
    ], loc="lower left", bbox_to_anchor=(.072, y_leg), ncol=4, frameon=False,
       fontsize=8.0)
    fig.legend(handles=[patches.Patch(fc=S.PHASE_COLORS[k], label=PHASE[k])
                        for k in S.PHASE_ORDER],
               loc="lower right", bbox_to_anchor=(.948, y_leg), ncol=4,
               frameon=False, fontsize=8.0)
    publish(fig, ds + "三行案例")
    print("出图", ds, flush=True)


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ["highD", "inD", "exiD", "rounD"]):
        plate(ds)
