#!/usr/bin/env python
"""第一类论文配图：3 行 × n 列的情景风险图（对标 RiskNet Fig.7–9）。

严格的版式约定（上一版配图没做到，是这次返工的主因）：
  * **每一列 = 一个 ego 的一次具体行为**，不同列的 ego 不同、行为不同；
  * 三行列数完全一致，列与列之间 x 方向共享同一个案例；
  * 行 1：真实正射底图 + 风险场热力 + 全部车辆有向框 + 文字标注；
  * 行 2：该时段的风险时序，峰值时刻用竖线标出，下方附四级相态色带；
  * 行 3：场内所有车辆的**完整轨迹**，峰值时刻的位置用圆点标出。

列的取材规则：由 `scan_cases.py` 自动检索「风险波动大、峰值明显、行为可叙述」的
案例，峰值时刻同时决定行 1 的渲染时刻与行 3 的圆点位置。
"""
from __future__ import annotations

import argparse
import json
import math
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

from experiments.viz import background as BG, i18n, style as S  # noqa: E402


def resolve_dir(ds: str, stored: str) -> str:
    """解析数据目录，**不信任** JSON 里记录的绝对路径。

    `runs/paper/*.json` 里的 `data_dir` 是生成那次运行时的绝对路径。换机器、换
    会话（沙箱的挂载点每次都不同）之后那个路径就失效了，而 `BG.draw` 找不到底图
    只会静默返回 False —— 图照出，但整块是深灰底，正射影像全丢。这是个只能靠眼睛
    发现的坑，所以这里每次都按当前环境重新解析，解析不到才回退到记录值。
    """
    if stored and os.path.isdir(stored):
        return stored
    try:
        import avf_config as C
        from experiments import dataset_registry as REG
        cand = REG.resolve_data_dir(ds, C.load_config())
        if os.path.isdir(cand):
            return cand
    except Exception:
        pass
    return stored


def ds_title(ds: str) -> str:
    return i18n.scene(ds)


def fig_no(ds: str) -> str:
    return {
        "highD": i18n.T("Risk quantification on straight motorway segments",
                        "高速公路直行路段的风险量化"),
        "inD": i18n.T("Risk quantification during intersection manoeuvres",
                      "城市交叉口机动过程的风险量化"),
        "rounD": i18n.T("Risk quantification during roundabout manoeuvres",
                        "环岛机动过程的风险量化"),
        "exiD": i18n.T("Risk quantification during merging and diverging",
                       "匝道汇入与驶出过程的风险量化"),
    }.get(ds, i18n.T("Risk quantification", "风险量化"))


# 案例行为标签与一句话风险语义是 run_paper_cases 写进 JSON 的英文串，这里按词典
# 翻译。查不到就原样输出（宁可露一句英文，也不要编一个意思不对的中文）。
BEHAVIOR_ZH = {
    "Car-following (go straight)": "跟驰直行",
    "Deceleration in car-following": "跟驰减速",
    "Lane change to the left": "向左变道",
    "Lane change to the right": "向右变道",
    "Merging / diverging": "汇入 / 驶出",
    "Crossing the intersection": "直行通过交叉口",
    "Turning left": "左转",
    "Turning right": "右转",
    "U-turn at intersection": "交叉口掉头",
    "Approaching the roundabout": "驶近环岛",
    "Entering the circular lane": "驶入环道",
    "Merging into the circular lane": "汇入环道",
    "Circulating in the roundabout": "环道内绕行",
    "Circulating through the roundabout": "绕行通过环岛",
    "Exiting the circular lane": "驶出环道",
    "Entering / exiting the roundabout": "进出环岛",
    "Go straight": "直行", "Lane changing": "变道中", "Decelerating": "减速",
    "Acceleration": "加速", "Crossing": "横穿", "Waiting": "等待", "U-turn": "掉头",
}

NOTE_ZH = {
    "Multiple lane-changing vehicles detected in the surrounding area.":
        "周围检测到多辆车正在变道。",
    "Merging into high-speed circulating flow with limited gaps.":
        "在可插间隙有限的情况下汇入高速环流。",
    "Vehicles accelerating to exit the roundabout cut across the path.":
        "加速驶出环岛的车辆横切本车路径。",
    "The left-turn path conflicts with the opposing through flow.":
        "左转路径与对向直行车流冲突。",
    "Merging into the through flow from a right turn.":
        "由右转汇入直行车流。",
    "Right-of-way conflict within the intersection.":
        "交叉口内部的路权冲突。",
    "Lane change executed with an insufficient longitudinal safety gap.":
        "纵向安全间隙不足时实施变道。",
    "Headway to the preceding vehicle is insufficient at high speed.":
        "高速行驶时与前车的车头时距不足。",
    "A lane-changing vehicle cuts into the ego lane ahead.":
        "变道车辆切入本车前方车道。",
}


def tr_behavior(s: str) -> str:
    return BEHAVIOR_ZH.get(str(s), str(s)) if i18n.is_zh() else str(s)


def tr_note(s: str) -> str:
    return NOTE_ZH.get(str(s), str(s)) if i18n.is_zh() else str(s)

# 行 1 的取景框（以 ego 为中心，单位米）与行 3 是否等比例。
# 高速场景必须用扁的取景框：强行 equal aspect 会把 400 m × 20 m 的路压成一条线，
# 这正是上一版"highD 就是一条直条"的直接原因之一。
VIEW = {"highD":  dict(w=140.0, h=33.0, equal_tracks=False),
        "exiD":   dict(w=150.0, h=46.0, equal_tracks=False),
        "inD":    dict(w=100.0, h=70.0, equal_tracks=True),
        "rounD":  dict(w=112.0, h=80.0, equal_tracks=True)}

# 行 3 的最小纵向量程（米）：高速数据集必须覆盖整幅车道，否则 y 轴自适应会把
# 几米的车道偏移放大成"剧烈甩动"，读者无从判断变道幅度。
MIN_Y_SPAN = {"highD": 24.0, "exiD": 30.0}

COL_W = 5.5          # 每列宽度（英寸）
BAND_ABOVE = 1.15    # 扁条带上方的标注带高度（英寸）
BAND_BELOW = 0.78    # 下方标注带


def view_box(ds, ego, bg_ext):
    """ego 居中的取景框，并尽量收进底图范围内（避免大片黑边）。"""
    v = VIEW.get(ds, dict(w=120.0, h=80.0, equal_tracks=True))
    w, h = v["w"], v["h"]
    cx, cy = float(ego["x"]), float(ego["z"])
    x0, x1 = cx - w / 2, cx + w / 2
    y0, y1 = cy - h / 2, cy + h / 2
    if bg_ext is not None:
        bx0, bx1 = bg_ext[0], bg_ext[1]
        by0, by1 = min(bg_ext[2], bg_ext[3]), max(bg_ext[2], bg_ext[3])
        if x1 - x0 <= bx1 - bx0:
            if x0 < bx0:
                x0, x1 = bx0, bx0 + w
            if x1 > bx1:
                x0, x1 = bx1 - w, bx1
        if y1 - y0 <= by1 - by0:
            if y0 < by0:
                y0, y1 = by0, by0 + h
            if y1 > by1:
                y0, y1 = by1 - h, by1
    return x0, x1, y0, y1, v


# --------------------------------------------- 可规避集 / 控制集的可视化
#
# 这一组函数是本图相对"纯风险场"方法的关键差异所在：风险场只告诉读者"哪里危险"，
# 而求解器真正算的是「固定动作 u、跨全部轨迹假设，P_hit(u) ≤ ε 是否可证」。把每个
# 候选动作的 ego 预演轨迹画到平面上，两个嵌套可规避集就从控制空间"投影"到了
# 工作空间，读者一眼能看出"还剩哪些机动是可证安全的"。
#
# 颜色语义全图统一：可证（P_hit ≤ ε）= 相态色表里的 safe 绿；超过 ε = danger 红。
# 线型区分动作来源：U_c 实线、U_e 虚线、u0（不干预）黑色点线。

CERT_OK = S.PHASE_COLORS["safe"]        # 可证通过
CERT_NO = S.PHASE_COLORS["danger"]      # 超过 ε
U0_COLOR = "#2b3138"


def _hull(pts: np.ndarray) -> np.ndarray:
    """二维凸包（Andrew monotone chain）。少于 3 个点时原样返回。

    自己实现而不是用 scipy.spatial：点数只有几十个，省一个重依赖，也避免共线
    点集触发 QhullError（紧急集里经常出现一排纯制动动作，它们严格共线）。
    """
    p = np.unique(np.asarray(pts, dtype=float).round(6), axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(ps):
        out = []
        for q in ps:
            while len(out) >= 2:
                a, b = out[-2], out[-1]
                if (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) > 1e-12:
                    break
                out.pop()
            out.append(q)
        return out

    lo, up = half(p), half(p[::-1])
    return np.asarray(lo[:-1] + up[:-1], dtype=float)


def _split(act: dict):
    """按 (集合, 是否可证) 把动作分组，并给出 u0。"""
    eps = float(act["epsilon_eff"])
    items = act["items"]
    u0 = next((a for a in items if a["set"] == "u0"), None)
    grp = {}
    for s in ("uc", "ue"):
        sub = [a for a in items if a["set"] == s]
        grp[s] = ([a for a in sub if a["p_hit"] <= eps + 1e-12],
                  [a for a in sub if a["p_hit"] > eps + 1e-12])
    return eps, u0, grp


def draw_action_fan(ax, act: dict, lw: float = 0.85, show_hull: bool = True,
                    zbase: int = 10) -> None:
    """工作空间里的动作扇面 + 两个嵌套动作集中可证部分的包络。"""
    eps, u0, grp = _split(act)

    for s, ls in (("ue", (0, (3.2, 1.8))), ("uc", "-")):
        ok, bad = grp[s]
        for a in bad:
            p = np.asarray(a["xy"], dtype=float)
            ax.plot(p[:, 0], p[:, 1], color=CERT_NO, lw=lw, ls=ls, alpha=0.70,
                    zorder=zbase, solid_capstyle="round")
        for a in ok:
            p = np.asarray(a["xy"], dtype=float)
            ax.plot(p[:, 0], p[:, 1], color=CERT_OK, lw=lw + 0.25, ls=ls,
                    alpha=0.95, zorder=zbase + 2, solid_capstyle="round")

    # 可证动作路径点的凸包 = 可规避集在工作空间的投影。U_e 先画（大），U_c 后画（小），
    # 嵌套关系直接看得见。
    if show_hull:
        for s, col, a_fill in (("ue", CERT_OK, 0.13), ("uc", S.ACCENT, 0.20)):
            ok, _ = grp[s]
            if len(ok) < 2:
                continue
            pts = np.concatenate([np.asarray(a["xy"], dtype=float) for a in ok])
            h = _hull(pts)
            if len(h) >= 3:
                ax.fill(h[:, 0], h[:, 1], facecolor=col, alpha=a_fill,
                        edgecolor=col, linewidth=1.0, zorder=zbase + 1)

    if u0 is not None:
        p = np.asarray(u0["xy"], dtype=float)
        ax.plot(p[:, 0], p[:, 1], color=U0_COLOR, lw=1.25, ls=(0, (1.1, 1.3)),
                zorder=zbase + 4, solid_capstyle="round")
        ax.plot([p[-1, 0]], [p[-1, 1]], marker="x", ms=4.6, mew=1.2,
                color=U0_COLOR, zorder=zbase + 5)


def fan_legend_handles(compact: bool = False):
    """动作扇面的图例句柄（两张图共用，保证语义一致）。"""
    h = [Line2D([], [], color=CERT_OK, lw=1.4,
                label=i18n.T("Certifiable: $P_{\\mathrm{hit}}(u)\\leq\\varepsilon$",
                             "可证：$P_{\\mathrm{hit}}(u)\\leq\\varepsilon$")),
         Line2D([], [], color=CERT_NO, lw=1.4,
                label=i18n.T("Exceeds $\\varepsilon$", "超过 $\\varepsilon$")),
         Line2D([], [], color=S.MUTED, lw=1.4, ls="-",
                label=i18n.T("comfort action $u\\in\\mathcal{U}_c$",
                             "舒适动作 $u\\in\\mathcal{U}_c$")),
         Line2D([], [], color=S.MUTED, lw=1.4, ls=(0, (3.2, 1.8)),
                label=i18n.T("emergency action $u\\in\\mathcal{U}_e$",
                             "紧急动作 $u\\in\\mathcal{U}_e$")),
         Line2D([], [], color=U0_COLOR, lw=1.4, ls=(0, (1.1, 1.3)),
                label=i18n.T("no intervention $u_0$", "不干预 $u_0$"))]
    if not compact:
        h += [Patch(facecolor=S.ACCENT, alpha=0.30, edgecolor=S.ACCENT,
                    label=i18n.T("certifiable $\\mathcal{U}_c$ hull",
                                 "可证 $\\mathcal{U}_c$ 凸包")),
              Patch(facecolor=CERT_OK, alpha=0.22, edgecolor=CERT_OK,
                    label=i18n.T("certifiable $\\mathcal{U}_e$ hull",
                                 "可证 $\\mathcal{U}_e$ 凸包"))]
    return h


def panel_control_space(ax, act: dict, first: bool, xlim=None, ylim=None) -> None:
    """控制空间 $(a_{\\mathrm{long}}, y_{\\mathrm{lat}})$ 本身。

    与工作空间扇面一一对应：同一个动作在这里是一个点、在那里是一条轨迹，颜色语义
    完全相同。阴影区是可证动作点的凸包（$\\mathcal{U}_c \\subseteq \\mathcal{U}_e$
    的可证部分）；注意 $A_c/A_e$ 是**标量安全水平**，不是这些集合的面积。
    """
    eps, u0, grp = _split(act)

    for s, col, a_fill in (("ue", CERT_OK, 0.15), ("uc", S.ACCENT, 0.22)):
        ok, _ = grp[s]
        if len(ok) < 3:
            continue
        h = _hull(np.array([[a["a_long"], a["y_lat"]] for a in ok]))
        if len(h) >= 3:
            ax.fill(h[:, 0], h[:, 1], facecolor=col, alpha=a_fill,
                    edgecolor=col, linewidth=1.0, zorder=3)

    for s, mk, ms in (("ue", "s", 26), ("uc", "o", 30)):
        ok, bad = grp[s]
        for sub, col, ec in ((bad, CERT_NO, "white"), (ok, CERT_OK, "#1f3d33")):
            if not sub:
                continue
            ax.scatter([a["a_long"] for a in sub], [a["y_lat"] for a in sub],
                       s=ms, marker=mk, facecolor=col, edgecolor=ec,
                       linewidth=0.6, zorder=6, alpha=0.95)
    if u0 is not None:
        ax.scatter([u0["a_long"]], [u0["y_lat"]], s=46, marker="x",
                   color=U0_COLOR, linewidth=1.3, zorder=8)

    ax.axhline(0.0, color=S.GRID, lw=0.6, zorder=1)
    ax.axvline(0.0, color=S.GRID, lw=0.6, zorder=1)
    # 高速跟驰等场景下横向动作会被净空约束整体过滤，控制集退化成 y_lat=0 的一条线。
    # 这是真实结果，但若放任 y 轴自适应会缩到 ±0.05 m，图上像是坏了——固定量程并
    # 把"只剩纵向动作"写在图上。
    ys = [a["y_lat"] for a in act["items"]]
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    if max(abs(min(ys)), abs(max(ys))) < 0.3:
        ax.text(0.5, 0.045, i18n.T("no lateral action admissible\n"
                                   "(clearance constraint)",
                                   "无可行横向动作\n（受净空约束）"),
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=6.3, color=S.MUTED, linespacing=1.3, style="italic")
    ax.set_xlabel(i18n.T("Deceleration $a_{\\mathrm{long}}$ (m/s$^2$)",
                         "纵向减速度 $a_{\\mathrm{long}}$ (m/s$^2$)"), labelpad=1.5)
    if first:
        ax.set_ylabel(i18n.T("Lateral clearance $y_{\\mathrm{lat}}$ (m)",
                             "横向净空 $y_{\\mathrm{lat}}$ (m)"))
    S.tidy(ax, grid_axis="both")

    txt = (i18n.T("$\\varepsilon_{\\mathrm{eff}}$ = %.3f\n"
                  "$A_c$ = %.3f,  $A_e$ = %.3f\n"
                  "certifiable  %d/%d $\\mathcal{U}_c$,  %d/%d $\\mathcal{U}_e$",
                  "$\\varepsilon_{\\mathrm{eff}}$ = %.3f\n"
                  "$A_c$ = %.3f,  $A_e$ = %.3f\n"
                  "可证  %d/%d $\\mathcal{U}_c$,  %d/%d $\\mathcal{U}_e$")
           % (eps, act["a_c"], act["a_e"], act["n_certifiable_uc"], act["n_uc"],
              act["n_certifiable_ue"], act["n_ue"]))
    ax.text(0.5, 1.015, txt, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=6.9, color=S.INK, linespacing=1.36)


# ------------------------------------------------------------------ 行 1

# 文字框落位用 **axes 分数坐标**，不再按数据坐标换算：取景框一变，按数据坐标算出的
# 位置就会跑到画面外（上一版就是这么飞出去的）。
# 高速场景的渲染条带又宽又扁，文字框压在上面会把路面全遮住 —— 所以放到条带
# **上下的留白带**里（fy>1 / fy<0），用引线指回车辆，这正是 RiskNet Fig.7 的做法。
SLOTS_BOX = [(0.010, 0.975, "left", "top"), (0.990, 0.975, "right", "top"),
             (0.010, 0.025, "left", "bottom"), (0.990, 0.025, "right", "bottom"),
             (0.010, 0.500, "left", "center"), (0.990, 0.500, "right", "center")]


def slots_wide(img_h: float):
    """扁条带的上下标注带落位（axes 分数坐标随画面高度换算）。"""
    up = 1.0 + BAND_ABOVE / max(img_h, 1e-6) * 0.80
    dn = -0.07
    return [(0.000, up, "left", "top"), (0.620, up, "left", "top"),
            (0.000, dn, "left", "top"), (0.620, dn, "left", "top"),
            (0.315, up, "left", "top"), (0.315, dn, "left", "top")]


def panel_field(ax, ds: str, data_dir: str, case: dict, show_cbar: bool,
                fan: bool = True):
    fld = case["field"]
    ext = fld["extent"]
    grid = np.asarray(fld["grid"], dtype=float)

    drew = BG.draw(ax, ds, case["recording"], data_dir, darken=0.42, zorder=0)
    if not drew:
        ax.set_facecolor("#20242b")

    # 热力图降权到 0.72：它现在是底层语境，动作扇面才是主角。不降权的话绿色的
    # 可证路径压在橙红热斑上几乎看不见。
    im = ax.imshow(grid, extent=ext, origin="lower", cmap=S.risk_cmap(),
                   vmin=0.0, vmax=max(1e-6, float(grid.max())),
                   interpolation="bicubic", zorder=2,
                   alpha=0.72 if fan else 1.0)

    agents = case["agents"]
    ego = next((a for a in agents if a["is_ego"]), None)
    x0, x1, y0, y1, _ = view_box(ds, ego, BG.extent_of(ds, case["recording"], data_dir))

    acts = case.get("actions") or []
    peak_act = next((a for a in acts if a.get("is_peak")), acts[-1] if acts else None)
    if fan and peak_act:
        draw_action_fan(ax, peak_act, lw=0.8, show_hull=True, zbase=10)

    for a in agents:
        if not (x0 - 6 <= a["x"] <= x1 + 6 and y0 - 6 <= a["z"] <= y1 + 6):
            continue
        vru = str(a["cls"]).lower() in ("pedestrian", "bicycle", "bike")
        if a["is_ego"]:
            fc, ec, lw = S.EGO_COLOR, S.EGO_EDGE, 1.3
        elif vru:
            fc, ec, lw = S.VRU_COLOR, "#7a2f1a", 0.9
        else:
            fc, ec, lw = S.OTHER_COLOR, S.OTHER_EDGE, 0.9
        S.obb(ax, a["x"], a["z"], a["yaw"], max(a["l"], 0.6), max(a["w"], 0.4),
              fc, ec, lw=lw, zorder=7 if a["is_ego"] else 6)
        t = ax.text(a["x"], a["z"] - max(a["w"], 1.2) * 1.5, str(a["id"]),
                    fontsize=5.0, ha="center", va="center", color="white",
                    zorder=9, path_effects=S.halo())
        t.set_clip_on(True)   # 否则画面外的车号会漏到坐标区下方（看着像乱码）

    # 文字标注：ego 必标，再挑 2 个"有行为"且在画面内的邻车
    def vis(a):
        return x0 <= a["x"] <= x1 and y0 <= a["z"] <= y1

    picks = [ego] if ego else []
    inter = [a for a in agents if (not a["is_ego"]) and vis(a)
             and a["behavior"] in ("Lane changing", "Turning left", "Turning right",
                                   "Decelerating", "Acceleration", "Crossing")]
    inter.sort(key=lambda a: math.hypot(a["x"] - ego["x"], a["z"] - ego["z"]))
    picks += inter[:2]
    if len(picks) < 3:
        rest = [a for a in agents if a not in picks and vis(a) and not a["is_ego"]]
        rest.sort(key=lambda a: math.hypot(a["x"] - ego["x"], a["z"] - ego["z"]))
        picks += rest[: 3 - len(picks)]

    wide = (x1 - x0) / max(y1 - y0, 1e-6) > 2.2
    img_h = COL_W * (y1 - y0) / max(x1 - x0, 1e-6)
    slots = slots_wide(img_h) if wide else SLOTS_BOX
    for (fx, fy, ha, va), a in zip(slots[:len(picks)], picks):
        if a is None:
            continue
        cls = str(a["cls"]).title().replace("Truck_Bus", "Truck")
        cls_zh = {"Car": "小客车", "Truck": "货车", "Van": "厢式车", "Bus": "客车",
                  "Trailer": "挂车", "Motorcycle": "摩托车",
                  "Pedestrian": "行人", "Bicycle": "自行车"}.get(cls, cls)
        head = (i18n.T("Ego vehicle", "主车") if a["is_ego"]
                else (cls_zh if i18n.is_zh() else cls))
        # ego 的行为用案例级标签，和这一列的标题保持一致。逐帧的 `_agent_behavior`
        # 看的是窗口内的瞬时运动，会和案例标签打架（标题写 Merging、框里写
        # Turning left），读者会以为是两辆车。
        beh = case["behavior"] if a["is_ego"] else a["behavior"]
        txt = i18n.T("%s, ID=%d\nSpeed = %.2f m/s\nBehavior: %s",
                     "%s，ID=%d\n速度 = %.2f m/s\n行为：%s") % (
            head, a["id"], a["speed"], tr_behavior(beh))
        if a["is_ego"]:
            txt += i18n.T("\nRisk: %s", "\n风险：%s") % _wrap(
                tr_note(case["risk_note"]), 24 if i18n.is_zh() else 32)
        S.callout(ax, (fx, fy), (a["x"], a["z"]), txt, fontsize=5.6,
                  ha=ha, va=va, leader=("#444a52" if wide else "white"))

    ax.set_xlim(x0, x1)
    ax.set_ylim((y1, y0) if BG.y_is_down(ds) else (y0, y1))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(S.INK)
    # 标题必须抬到上方标注带之上，否则会和文字框叠在一起
    pad_pt = (BAND_ABOVE * 0.88 * 72) if wide else 6
    ax.set_title(i18n.T("%s\n$t=%.1f$ s,  $P_{\\mathrm{hit}}=%.2f$,  phase: %s",
                        "%s\n$t=%.1f$ s，$P_{\\mathrm{hit}}=%.2f$，相态：%s")
                 % (tr_behavior(case["behavior"]), case["peak_t_s"],
                    fld["p_hit0"], i18n.phase(fld["phase"])),
                 fontsize=8.8, pad=pad_pt)
    if show_cbar:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.020, pad=0.008,
                                aspect=12, shrink=1.0)
        cb.set_label(i18n.T("Spatial collision risk", "空间碰撞风险"), fontsize=7)
        cb.ax.tick_params(labelsize=6.2)
        cb.outline.set_linewidth(0.6)
    return im


def _wrap(s: str, n: int) -> str:
    """按宽度折行。中文没有空格，按字符数切；英文按词切。"""
    s = str(s)
    if i18n.is_zh():
        # 中文每字约占两个西文字符宽，n 已按中文给小一些，这里直接按字数切
        out = [s[i:i + n] for i in range(0, len(s), n)] or [""]
        return "\n      ".join(out)
    out, line = [], ""
    for w in s.split():
        if len(line) + len(w) + 1 > n:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        out.append(line)
    return "\n      ".join(out)


# ------------------------------------------------------------------ 行 2

def panel_series(ax, case: dict, first: bool):
    ser = case["series"]
    t = np.asarray([s["t_s"] for s in ser])
    p = np.asarray([s["p_hit0"] for s in ser])
    ax.fill_between(t, 0, p, color=S.ACCENT, alpha=0.26, zorder=3, linewidth=0)
    ax.plot(t, p, color=S.ACCENT, lw=1.5, zorder=5,
            label=i18n.T("Ours ($P_{\\mathrm{hit}}$)", "本文 ($P_{\\mathrm{hit}}$)"))

    for key, col, lab, ls in (("ttc", S.ACCENT2, "1 − TTC/5 s", "--"),
                              ("thw", S.ACCENT3, "1 − THW/3 s", ":")):
        v = []
        for s in ser:
            x = s.get(key)
            v.append(np.nan if x is None else
                     float(np.clip(1.0 - x / (5.0 if key == "ttc" else 3.0), 0, 1)))
        ax.plot(t, v, color=col, lw=1.0, ls=ls, alpha=0.9, zorder=4, label=lab)

    pk = case["peak_t_s"]
    ax.axvline(pk, color=S.ACCENT2, lw=1.0, ls="-", alpha=0.85, zorder=6)
    ax.plot([pk], [p.max()], marker="o", ms=4.6, mfc=S.ACCENT2, mec="white",
            mew=0.8, zorder=8)
    ax.annotate(i18n.T("peak", "峰值"), xy=(pk, p.max()), xytext=(4, -1),
                textcoords="offset points", fontsize=6.4, color=S.ACCENT2,
                va="center")

    # 相态色带贴在坐标区正下方；xlabel 必须加大 labelpad 让开，否则会压在色带上
    ax.set_ylim(0, 1.08)
    ax.set_xlim(float(t.min()), float(t.max()))
    S.tidy(ax)
    ax.set_xticklabels([])        # 刻度数字交给下方的相态带子图去画
    if first:
        ax.set_ylabel(i18n.t_risk())
        ax.legend(loc="upper left", ncol=1, handlelength=1.5, borderpad=0.30,
                  labelspacing=0.24, fontsize=6.6)
    else:
        ax.set_yticklabels([])


def panel_phase(ax, case: dict, first: bool):
    """相态色带做成**独立的窄子图**。

    早先用 `transform=get_xaxis_transform()` 把色带画在坐标区外，位置依赖留白量，
    稍微改一下行高就会压住 x 轴刻度或下一行的子图编号。独立子图由 gridspec 保证
    不重叠，也让 x 轴刻度只画一次。
    """
    ser = case["series"]
    t = [s["t_s"] for s in ser]
    S.phase_strip(ax, t, [s["phase"] for s in ser], y0=0.0, h=1.0)
    ax.set_xlim(min(t), max(t))
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="x", length=2.5, pad=1.5)
    ax.set_xlabel(i18n.t_time_s(), labelpad=2)
    if first:
        ax.set_ylabel(i18n.T("phase", "相态"), rotation=0, fontsize=6.4,
                      color=S.MUTED, ha="right", va="center", labelpad=8)


# ------------------------------------------------------------------ 行 3

def panel_tracks(ax, ds: str, case: dict, first: bool):
    """全时段完整轨迹；峰值时刻各车位置打点。

    高速数据集**不能**用 equal aspect：400 m × 20 m 的路等比例画出来就是一条线
    （上一版 highD/exiD 第三行"一条直条"正是这个原因，而不是数据没有横向运动）。
    """
    kf = case["peak_frame"]
    agents = {a["id"]: a for a in case["agents"]}
    # 优先画 ego，其次画求解器实际纳入的邻车，再按离 ego 远近补足
    ego = next((a for a in case["agents"] if a["is_ego"]), None)

    def rank(k):
        a = agents.get(int(k), {})
        if a.get("is_ego"):
            return (0, 0.0)
        d = math.hypot(a.get("x", 0) - ego["x"], a.get("z", 0) - ego["z"]) if ego else 0
        return (1 if a.get("in_solver") else 2, d)

    ids = sorted(case["tracks"], key=rank)
    pal = [S.ACCENT, S.ACCENT2, S.ACCENT3, S.ACCENT4, "#6a4c93", "#0f766e",
           "#9d174d", "#4a6fa5"]
    shown, xs, ys = 0, [], []
    for tid in ids:
        pts = np.asarray(case["tracks"][tid], dtype=float)
        if pts.shape[0] < 3:
            continue
        a = agents.get(int(tid), {})
        is_ego = bool(a.get("is_ego"))
        col = S.EGO_EDGE if is_ego else pal[(shown + 1) % len(pal)]
        ax.plot(pts[:, 1], pts[:, 2], color=col, lw=2.2 if is_ego else 1.25,
                alpha=0.95 if is_ego else 0.82, zorder=6 if is_ego else 4,
                label=(i18n.T("ID %d (ego)", "ID %d（主车）") % int(tid)) if is_ego
                else "ID %d" % int(tid),
                solid_capstyle="round")
        xs.append(pts[:, 1]), ys.append(pts[:, 2])
        j = int(np.argmin(np.abs(pts[:, 0] - kf)))
        ax.plot([pts[j, 1]], [pts[j, 2]], marker="o",
                ms=6.4 if is_ego else 4.6,
                mfc=S.EGO_COLOR if is_ego else col,
                mec="#10151c" if is_ego else "white",
                mew=1.0 if is_ego else 0.7, zorder=9)
        shown += 1
        if shown >= 7:
            break
    S.tidy(ax, grid_axis="both")
    if xs:
        X, Y = np.concatenate(xs), np.concatenate(ys)
        mx = 0.04 * max(np.ptp(X), 1.0)
        ylo, yhi = float(Y.min()), float(Y.max())
        # 高速场景若只按数据自适应，几辆同车道的车会把 y 轴压成 4 m 量程，
        # 于是变道幅度被放得面目全非（看上去像剧烈甩动）。给一个最小量程，
        # 让纵向尺度始终能反映"几条车道"的真实宽度。
        span_min = MIN_Y_SPAN.get(ds, 0.0)
        if yhi - ylo < span_min:
            c = 0.5 * (ylo + yhi)
            ylo, yhi = c - span_min / 2, c + span_min / 2
        my = 0.10 * max(yhi - ylo, 1.0)
        ax.set_xlim(X.min() - mx, X.max() + mx)
        lo, hi = ylo - my, yhi + my
        ax.set_ylim((hi, lo) if BG.y_is_down(ds) else (lo, hi))
    if VIEW.get(ds, {}).get("equal_tracks", True):
        ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(i18n.T("X (m)", "X (m)"))
    if first:
        ax.set_ylabel(i18n.T("Y (m)", "Y (m)"))
    ax.legend(loc="best", ncol=2, handlelength=1.2, columnspacing=0.7,
              borderpad=0.28, labelspacing=0.2, fontsize=6.2)


# ------------------------------------------------------------------ 组图

def make(path: str, outdir: str, fmts=("png", "pdf")) -> str:
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    ds = doc["dataset"]
    cases = doc["cases"]
    n = len(cases)

    # 列宽固定；行 1 的"画面高度"按取景框真实长宽比算，再额外留出上下标注带。
    # 扁条带（高速）需要的标注带大，方框型（路口/环岛）的标注在画面内，不需要。
    data_dir = resolve_dir(ds, doc.get("data_dir"))
    v = VIEW.get(ds, dict(w=120.0, h=80.0))
    img_h = COL_W * (v["h"] / v["w"])
    wide = v["w"] / v["h"] > 2.2
    h1 = img_h + (BAND_ABOVE + BAND_BELOW if wide else 0.35)
    h2, h_ph = 1.95, 0.26          # 风险曲线 + 相态带
    h3 = 2.70 if wide else max(2.55, img_h * 0.92)
    # 底部留白要容下**两排**图例（相态 + 动作扇面），比原来多 0.45 in
    fig_h = h1 + h2 + h_ph + h3 + 2.90
    fig = plt.figure(figsize=(COL_W * n, fig_h))

    # 三层 gridspec：外层 3 行之间留白，中间一行再嵌套拆成「曲线 + 相态带」且
    # 两者 hspace=0 严丝合缝。单层 gridspec 的 hspace 是全局的，做不到"曲线与
    # 相态带零间距、但与上下两行有间距"——这正是上一版相态带压住 x 轴与 (a3)
    # 标签的根因。
    outer = fig.add_gridspec(3, 1, height_ratios=[h1, h2 + h_ph, h3],
                             hspace=0.78 / (fig_h / 3.0),
                             left=0.052, right=0.962,
                             top=1 - 1.05 / fig_h, bottom=1.25 / fig_h)
    gs1 = outer[0].subgridspec(1, n, wspace=0.155)
    gs2 = outer[1].subgridspec(2, n, height_ratios=[h2, h_ph],
                               hspace=0.0, wspace=0.155)
    gs3 = outer[2].subgridspec(1, n, wspace=0.165)

    tags = "abcdefghij"
    for j, case in enumerate(cases):
        ax1 = fig.add_subplot(gs1[0, j])
        panel_field(ax1, ds, data_dir, case, show_cbar=(j == n - 1))
        S.panel_tag(ax1, "(%s1)" % tags[j], dx=-0.02, dy=1.13)

        ax2 = fig.add_subplot(gs2[0, j])
        panel_series(ax2, case, first=(j == 0))
        S.panel_tag(ax2, "(%s2)" % tags[j], dx=-0.02, dy=1.17)

        axp = fig.add_subplot(gs2[1, j])
        panel_phase(axp, case, first=(j == 0))

        ax3 = fig.add_subplot(gs3[0, j])
        panel_tracks(ax3, ds, case, first=(j == 0))
        S.panel_tag(ax3, "(%s3)" % tags[j], dx=-0.02, dy=1.12)

    handles = [Patch(facecolor=S.PHASE_COLORS[p], edgecolor="none",
                     label=i18n.phase(p)) for p in S.PHASE_ORDER]
    handles += [Line2D([], [], marker="o", ls="none", mfc=S.EGO_COLOR,
                       mec="#10151c", ms=6,
                       label=i18n.T("Ego at peak-risk instant", "峰值风险时刻的主车")),
                Patch(facecolor=S.OTHER_COLOR, edgecolor=S.OTHER_EDGE,
                      label=i18n.t_surrounding())]
    # 第二排图例专讲动作扇面，和相态图例分开，避免读者把两套颜色语义混在一起
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.62 / fig_h), fontsize=7.6,
               handlelength=1.5)
    fig.legend(handles=fan_legend_handles(), loc="lower center", ncol=7,
               frameon=False, bbox_to_anchor=(0.5, 0.10 / fig_h), fontsize=7.0,
               handlelength=1.8, columnspacing=1.1)
    fig.suptitle("%s — %s" % (fig_no(ds), ds_title(ds)),
                 fontsize=11.5, y=1 - 0.30 / fig_h)

    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, "fig_scenario_%s%s" % (ds, i18n.suffix()))
    for f in fmts:
        fig.savefig("%s.%s" % (base, f), dpi=330 if f == "png" else None)
    plt.close(fig)
    return base


# ------------------------------------------- 可规避集随冲突演化（新增主图）

def _collapse_score(case: dict) -> float:
    """挑"可规避集收缩得最清楚"的案例：首时刻可证比例高、末时刻低、相态有层次。"""
    acts = case.get("actions") or []
    if len(acts) < 2:
        return -1.0
    def frac(a):
        n = max(1, a["n_uc"] + a["n_ue"])
        return (a["n_certifiable_uc"] + a["n_certifiable_ue"]) / n
    drop = frac(acts[0]) - frac(acts[-1])
    n_phase = len({a["phase"] for a in acts})
    rich = min(1.0, (acts[0]["n_uc"] + acts[0]["n_ue"]) / 20.0)
    return drop + 0.35 * n_phase + 0.5 * rich


def make_avoidable(path: str, outdir: str, fmts=("png", "pdf")) -> str:
    """可规避集随冲突发展而收缩 —— 本方法区别于纯风险场方法的核心证据。

    三列 = 同一个案例的三个递进时刻；每列上下两格：
      上  工作空间：真实底图 + 降权的风险场 + 候选动作扇面 + 可证动作包络；
      下  控制空间：同一批动作在 $(a_{\\mathrm{long}}, y_{\\mathrm{lat}})$ 平面上的点，
          阴影是可证子集 —— 与上格一一对应。
    底部跨列画风险时序，三个时刻用竖线标出，读者能把"收缩"和曲线对上。
    """
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    ds = doc["dataset"]
    case = max(doc["cases"], key=_collapse_score)
    acts = case.get("actions") or []
    if len(acts) < 2:
        raise RuntimeError("%s 没有多时刻动作集，先跑 run_paper_cases --patch-actions" % ds)
    n = len(acts)

    # ---- 先把三列**共用**的取景框算出来，再据此定版面。
    # 动作扇面在高速场景是又长又扁的（纯纵向制动，100 m × 0 m），塞进方形画框会
    # 空掉一大半；在环岛/路口是接近方形的。所以画面长宽比必须由数据决定。
    ego0 = next(a for a in case["agents"] if a["is_ego"])
    boxes = []
    for act in acts:
        e = next((a for a in (act.get("agents") or []) if a["is_ego"]), ego0)
        p = np.concatenate([np.asarray(x["xy"], dtype=float) for x in act["items"]]
                           + [np.array([[e["x"], e["z"]]])])
        boxes.append((float(p[:, 0].min()), float(p[:, 0].max()),
                      float(p[:, 1].min()), float(p[:, 1].max())))
    span_x = max(b[1] - b[0] for b in boxes)
    span_y = max(b[3] - b[2] for b in boxes)
    half_x = max(12.0, span_x / 2 + 8.0)
    half_y = max(12.0, span_y / 2 + 8.0)
    # 画面不要比 3.2:1 更扁，否则车辆小到看不清朝向
    if half_x / half_y > 3.2:
        half_y = half_x / 3.2
    if half_y / half_x > 1.6:
        half_x = half_y / 1.6

    # 控制空间三列共用量程：各自归一化的话，(d) 的 ±0.4 m 和 (e) 的 ±2.2 m 画出来
    # 一样大，"可行横移范围缩小了 5 倍"这件事反而看不见。
    all_a = [x for act in acts for x in act["items"]]
    ax_max = max(abs(x["a_long"]) for x in all_a)
    ay_max = max(abs(x["y_lat"]) for x in all_a)
    c_xlim = (-0.45, ax_max * 1.12 + 0.3)
    c_ylim = ((-2.8, 2.8) if ay_max < 0.3
              else (-ay_max * 1.28, ay_max * 1.28))

    col_w = min(6.2, max(4.2, 14.8 / n))
    row1_h = col_w * half_y / half_x
    h2, h3 = 2.5, 1.9
    fig_w = col_w * n
    fig_h = row1_h + h2 + h3 + 2.45
    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = fig.add_gridspec(3, 1, height_ratios=[row1_h, h2, h3],
                             hspace=0.40 * 3 / max(fig_h / 3.0, 1e-6),
                             left=0.058, right=0.982,
                             top=1 - 1.15 / fig_h, bottom=1.05 / fig_h)
    gs1 = outer[0].subgridspec(1, n, wspace=0.085)
    gs2 = outer[1].subgridspec(1, n, wspace=0.175)
    ax_t = fig.add_subplot(outer[2])

    ego = next(a for a in case["agents"] if a["is_ego"])
    data_dir = resolve_dir(ds, doc.get("data_dir"))
    bg_ext = BG.extent_of(ds, case["recording"], data_dir)
    # 色标跨三列共用：各列各自归一化的话，颜色深浅就不能横向比较了
    vmax = max(1e-6, max(float(np.asarray(a["field"]["grid"]).max())
                         for a in acts if "field" in a))

    for j, act in enumerate(acts):
        # ---- 上：工作空间。位姿与风险场都取**该时刻**的，与动作扇面同源
        ax = fig.add_subplot(gs1[0, j])
        if not BG.draw(ax, ds, case["recording"], data_dir, darken=0.46):
            ax.set_facecolor("#20242b")
        if "field" in act:
            ax.imshow(np.asarray(act["field"]["grid"], dtype=float),
                      extent=act["field"]["extent"], origin="lower",
                      cmap=S.risk_cmap(), vmin=0.0, vmax=vmax,
                      interpolation="bicubic", zorder=2, alpha=0.58)
        scene_agents = act.get("agents") or case["agents"]
        ego_now = next((a for a in scene_agents if a["is_ego"]), ego)
        for a in scene_agents:
            vru = str(a["cls"]).lower() in ("pedestrian", "bicycle", "bike")
            fc, ec, lw = ((S.EGO_COLOR, S.EGO_EDGE, 1.3) if a["is_ego"]
                          else ((S.VRU_COLOR, "#7a2f1a", 0.8) if vru
                                else (S.OTHER_COLOR, S.OTHER_EDGE, 0.8)))
            S.obb(ax, a["x"], a["z"], a["yaw"], max(a["l"], 0.6),
                  max(a["w"], 0.4), fc, ec, lw=lw,
                  zorder=7 if a["is_ego"] else 6)
        # 周车的预测模态（淡色细线）：说明扇面是在"对手会怎么走"的分布下评估的
        for mlist in (act.get("predictions") or {}).values():
            for m in mlist:
                q = np.asarray(m["xy"], dtype=float)
                ax.plot(q[:, 0], q[:, 1], color="#dfe6ee", lw=0.55,
                        alpha=0.30 + 0.5 * float(m["prob"]), zorder=8,
                        solid_capstyle="round")
        draw_action_fan(ax, act, lw=1.0, show_hull=True, zbase=10)

        # 取景：把"ego 当前位置 + 整个动作扇面"居中框住。半宽/半高是三列共用的
        # （上面按数据算好的），这样三列可以直接横向比较"扇面缩了多少"。
        bx = boxes[j]
        cx, cy = 0.5 * (bx[0] + bx[1]), 0.5 * (bx[2] + bx[3])
        x0, x1 = cx - half_x, cx + half_x
        y0, y1 = cy - half_y, cy + half_y
        if bg_ext is not None:          # 收进底图，避免大片黑边
            gx0, gx1 = bg_ext[0], bg_ext[1]
            gy0, gy1 = min(bg_ext[2], bg_ext[3]), max(bg_ext[2], bg_ext[3])
            if x1 - x0 <= gx1 - gx0:
                if x0 < gx0:
                    x0, x1 = gx0, gx0 + 2 * half_x
                if x1 > gx1:
                    x0, x1 = gx1 - 2 * half_x, gx1
            if y1 - y0 <= gy1 - gy0:
                if y0 < gy0:
                    y0, y1 = gy0, gy0 + 2 * half_y
                if y1 > gy1:
                    y0, y1 = gy1 - 2 * half_y, gy1
        ax.set_xlim(x0, x1)
        ax.set_ylim((y1, y0) if BG.y_is_down(ds) else (y0, y1))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(S.INK)
        # 相态色块放在标题行左侧，一眼看出这一列处在哪一级
        ax.set_title(i18n.T("$t$ = %.1f s   ·   %s\n"
                            "$P_{\\mathrm{hit}}(u_0)$ = %.3f,   "
                            "$A_c$ = %.3f,   $A_e$ = %.3f",
                            "$t$ = %.1f s   ·   %s\n"
                            "$P_{\\mathrm{hit}}(u_0)$ = %.3f，"
                            "$A_c$ = %.3f，$A_e$ = %.3f")
                     % (act["t_s"], i18n.phase(act["phase"]), act["p_hit0"],
                        act["a_c"], act["a_e"]),
                     fontsize=8.6, pad=5, linespacing=1.45,
                     color=S.PHASE_COLORS.get(act["phase"], S.INK))
        # 编号画在**画面内**左上角：行 1 的高度随数据集变化很大，用 axes 外偏移
        # （dy>1）在竖长画面上会被推到 suptitle 之上。
        ax.text(0.022, 0.975, "(%s)" % "abc"[j], transform=ax.transAxes,
                fontsize=9.5, fontweight="bold", color="white", va="top",
                ha="left", zorder=30, path_effects=S.halo(1.6))

        # ---- 下：控制空间
        axc = fig.add_subplot(gs2[0, j])
        panel_control_space(axc, act, first=(j == 0), xlim=c_xlim, ylim=c_ylim)
        axc.text(-0.015, 1.345, "(%s)" % "def"[j], transform=axc.transAxes,
                 fontsize=9.5, fontweight="bold", color=S.INK, va="top",
                 ha="left")

    # ---- 底：风险时序 + 三个时刻的竖线
    ser = case["series"]
    t = np.asarray([s["t_s"] for s in ser])
    p = np.asarray([s["p_hit0"] for s in ser])
    ax_t.fill_between(t, 0, p, color=S.ACCENT, alpha=0.22, linewidth=0, zorder=3)
    ax_t.plot(t, p, color=S.ACCENT, lw=1.5, zorder=5,
              label=i18n.T("$P_{\\mathrm{hit}}(u_0)$ without intervention",
                           "不干预时的 $P_{\\mathrm{hit}}(u_0)$"))
    ax_t.plot(t, [s["a_e"] for s in ser], color=CERT_OK, lw=1.3, ls="--",
              zorder=5, label=i18n.T("$A_e$ (emergency)", "$A_e$（紧急动作集）"))
    ax_t.plot(t, [s["a_c"] for s in ser], color=S.ACCENT4, lw=1.1, ls=":",
              zorder=5, label=i18n.T("$A_c$ (comfort)", "$A_c$（舒适动作集）"))
    for j, act in enumerate(acts):
        ax_t.axvline(act["t_s"], color=S.INK, lw=0.9, ls="-", alpha=0.75, zorder=6)
        # 标签放在坐标区**上沿之外**：放在区内会被曲线或图例压住
        ax_t.annotate("(%s)" % "abc"[j], xy=(act["t_s"], 1.0),
                      xycoords=ax_t.get_xaxis_transform(),
                      xytext=(2.5, 3.5), textcoords="offset points",
                      fontsize=8.0, fontweight="bold", color=S.INK, va="bottom",
                      annotation_clip=False)
    # 相态带压到刻度数字下方，xlabel 再往下让一截
    S.phase_strip(ax_t, list(t), [s["phase"] for s in ser], y0=-0.34, h=0.085)
    ax_t.set_xlim(float(t.min()), float(t.max()))
    ax_t.set_ylim(0, 1.06)
    ax_t.set_xlabel(i18n.t_time_s(), labelpad=26)
    ax_t.set_ylabel(i18n.T("Risk / attainable safety level", "风险 / 可达安全水平"))
    # 图例竖排放在中右：左上会压住 (a) 标签与 a_e 曲线，横排放右下会溢出画布右缘
    ax_t.legend(loc="center right", ncol=1, fontsize=7.2, handlelength=1.8,
                borderpad=0.4, labelspacing=0.3, framealpha=0.94)
    S.tidy(ax_t)

    h = fan_legend_handles()
    h.append(Line2D([], [], color="#aab4c0", lw=0.9,
                    label=i18n.T("predicted modes of surrounding vehicles",
                                 "周围车辆的预测模态")))
    fig.legend(handles=h, loc="lower center", ncol=8, frameon=False,
               bbox_to_anchor=(0.5, 0.008), fontsize=7.4,
               handlelength=1.8, columnspacing=1.2)
    fig.suptitle(
        i18n.T("Shrinking of the certifiable control set as the conflict "
               "develops — %s, ego ID %d (%s)",
               "冲突发展过程中可证控制集的收缩 —— %s，主车 ID %d（%s）")
        % (ds_title(ds), ego["id"], tr_behavior(case["behavior"])),
        fontsize=11.8, y=1 - 0.34 / fig_h)

    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, "fig_avoidable_set_%s%s" % (ds, i18n.suffix()))
    for f in fmts:
        fig.savefig("%s.%s" % (base, f), dpi=330 if f == "png" else None)
    plt.close(fig)
    return base


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--outdir", default="runs/figs")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    ap.add_argument("--lang", default="en", choices=["en", "zh"])
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["scenario", "avoidable"])
    a = ap.parse_args()
    S.apply(a.lang)
    i18n.set_lang(a.lang)
    want = set(a.only) if a.only else {"scenario", "avoidable"}
    for p in a.inputs:
        if "scenario" in want:
            print("→", make(p, a.outdir, tuple(a.formats)))
        if "avoidable" in want:
            try:
                print("→", make_avoidable(p, a.outdir, tuple(a.formats)))
            except Exception as exc:                   # noqa: BLE001
                print("   可规避集演化图失败：%r" % (exc,))
    return 0


if __name__ == "__main__":
    sys.exit(main())
