# -*- coding: utf-8 -*-
"""「QTP 预测 → 不确定性 → 自车安全场」三联图。

这张图回答的问题：**他车轨迹是怎么预测的，预测的不确定性长什么样，又怎么变成
自车的安全场。** 此前所有配图都把预测画成细线，但 QTP 的分位数头输出的是
逐步高斯——近端窄、远端宽、沿运动方向拉长的一串"安全圈"，从没可视化过。

(a) 多模态预测 + 逐步高斯椭圆包络（线宽=模态概率），叠真实未来轨迹作对照，
    右下角**末端放大 inset** 把 1σ 圈按真实比例放大给读者看
(b) 共形校准前后的圈半径随时间增长曲线
(c) 把这些圈按模态概率加权积分，得到**可保证场** A(x)=min_u P_hit(x,u)

数据来自 `tools/export_qtp_plate.py`（它从 predictor 里取 `meta.cov_profile`，
而不是 run_paper_cases 存的那个标量 σ）。

取景与版式（2026-12-08 重写，修掉四个真问题）
---------------------------------------------
1. **安全圈看不见**：末端 1σ 半径只有 0.3–0.9 m，而取景量程 ~100 m，圈直径不到
   3 个像素、还压在白色预测线下面。现在主图把椭圆画在轨迹线之上、逐步都画，
   并加一个按真实比例放大的 inset（带比例尺与引线）。
2. **概率场末端被硬切**：根因在导出侧（场原本固定算自车 ±42 m 方框，而预测走廊
   长 90 m），已在 `export_qtp_plate.py` 改成按走廊自适应。
3. **主车被裁掉**：旧取景在"纵向撑不开→改横向收紧"那一支里会把量程砍到比内容框
   还小，直接裁掉画面角落的车。现在取景**只放大不缩小**：先取内容框，再按面板
   宽高比补齐短边，只平移中心去贴合底图有效范围，绝不压缩。
4. **版式按数据集名硬编码**：exiD 这个案例的内容框是 71×90 m 的竖长方形，却被
   当成 highD 那样的扁带走竖排，地图面板又扁又宽、四周全是黑。现在版式由
   **内容框宽高比**决定，面板高度也按它动态算。

(c) 的口径（2026-12-08 再次修正）
--------------------------------
曾经画的是 `risk_field.compute` 的 **R_static(x)**：把自车**冻结**在格点上 3 s。
那是 DRIFT/RiskNet 一类静止自车风险场的口径，恰恰是本工作要超越的基线——自车不许
动，他车预测走廊扫过之处全被涂红，highD 实测 R_static>0.5 的格点占 8.9%，比同帧
可保证场的 2.5% 多出三倍有余，和三行案例图完全对不上账。
现在统一到 **A(x) = min_{u∈U_e∪{u0}} P_hit(x,u)**，与三行案例图第②行、与 03 求解器
判定可规避性的量**同口径同函数**，图注那句"用的正是同一个积分"才站得住。
"""
from pathlib import Path
import json
import math
import sys
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, patches
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.viz import background as BG, style as S, i18n  # noqa: E402

OUT = ROOT / "docs" / "修订图件" / "结构与案例"
S.apply("zh")
i18n.set_lang("zh")
plt.rcParams.update({"svg.fonttype": "none", "font.size": 9,
                     "axes.unicode_minus": False})

INK = "#202629"
HEAT = colors.LinearSegmentedColormap.from_list("contact", [
    (0, (.09, .06, .17, 0)), (.035, (.15, .12, .37, .22)),
    (.16, (.17, .29, .68, .66)), (.33, (.08, .61, .79, .84)),
    (.55, (.24, .77, .56, .89)), (.72, (1, .85, .22, .91)),
    (.87, (1, .45, .07, .96)), (1, (.73, .08, .045, .97))])
C_RAW, C_CAL, C_TRUE = "#d98032", "#2f7fa8", "#17a673"
C_RING, C_RING_E = "#4aa8e0", "#bfe4fa"

# 内容框宽高比超过这个值就走竖排（地图各占满整幅宽度），否则横排 1×3。
WIDE_AR = 2.0
PAD_M = 7.0          # 内容框外扩
EGO_PAD_M = 15.0     # 自车**专属**外扩：主车贴在取景框边缘会被裁一半、标签也掉出去
MIN_SPAN_M = 26.0    # 内容框短边下限，太窄时车都画不下


def ellipse(cov, k=1.0):
    """协方差 [xx, xz, zz] → (宽, 高, 角度°)，k 为倍数（k=1 即 1σ）。"""
    xx, xz, zz = (float(v) for v in cov)
    m = np.array([[xx, xz], [xz, zz]])
    vals, vecs = np.linalg.eigh(m)
    vals = np.maximum(vals, 1e-9)
    ang = math.degrees(math.atan2(vecs[1, -1], vecs[0, -1]))
    return 2 * k * math.sqrt(vals[-1]), 2 * k * math.sqrt(vals[0]), ang


def pred_error(modes, truth, fps, dt):
    """minADE/minFDE（跨模态取最优）。

    真实轨迹是**逐帧**采样（fps），预测是 dt 步长，必须按 step=fps*dt 抽样对齐；
    直接逐元素相减会得出 20–45 m 的荒谬误差（曾因此误判预测模块失效）。
    返回 (best_mode_idx, ade, fde, t, err_series)。
    """
    gt = np.asarray(truth, dtype=float)
    step = int(round(float(fps) * float(dt)))
    best = None
    for k, m in enumerate(modes):
        pr = np.asarray(m["xy"], dtype=float)
        n = min(len(pr), (len(gt) - 1) // max(step, 1))
        if n < 3:
            continue
        err = np.hypot(*(pr[:n] - gt[step:step * n + 1:step]).T)
        if best is None or err.mean() < best[1]:
            best = (k, float(err.mean()), float(err[-1]),
                    np.arange(1, n + 1) * dt, err)
    return best


def radius_series(modes, dt):
    """每个模态的等效圈半径随时间（√平均特征值），按概率加权成一条代表曲线。"""
    acc, wsum = None, 0.0
    for m in modes:
        if not m.get("cov"):
            continue
        r = np.array([math.sqrt(max(1e-9, (c[0] + c[2]) / 2.0)) for c in m["cov"]])
        acc = r * m["prob"] if acc is None else acc + r * m["prob"]
        wsum += m["prob"]
    if acc is None or wsum <= 0:
        return None, None
    r = acc / wsum
    return (np.arange(1, len(r) + 1) * dt), r


def pick_participant(doc):
    """挑一个**有运动**的参与者来展示。

    默认取最近的那个会踩坑：inD 54 的冲突对象 59 在 3 s 预测时域内只移动 2 m，
    安全圈几乎不增长，整张图看不出"近端窄、远端宽"这个要点。
    这里按真实位移排序，位移太小的一律跳过。
    """
    best, best_d = None, -1.0
    for p in doc["participants"]:
        gt = np.asarray(doc["truth"].get(p) or [], dtype=float)
        if gt.shape[0] < 2:
            continue
        d = float(np.hypot(*(gt[-1] - gt[0])))
        if d > best_d:
            best, best_d = p, d
    return best or doc["participants"][0]


def valid_extent(img, extent):
    """底图四周常有大片全黑填充（exiD 尤甚）→ 按非黑像素定出有效范围。

    底图可能是 float32(0–1) 也可能是 uint8(0–255)：阈值必须按值域取，写死 12
    会让 float 图一个像素都判不出"非黑"，静默退回全图（黑边照旧）。
    """
    a = np.asarray(img)[..., :3]
    thr = 0.05 if a.dtype.kind == "f" else 12
    m = a.max(axis=2) > thr
    ex0, ex1 = min(extent[0], extent[1]), max(extent[0], extent[1])
    ez0, ez1 = min(extent[2], extent[3]), max(extent[2], extent[3])
    if not m.any():
        return ex0, ex1, ez0, ez1
    rs, cs = np.where(m)
    h, w = m.shape
    return (ex0 + (ex1 - ex0) * cs.min() / w,
            ex0 + (ex1 - ex0) * (cs.max() + 1) / w,
            ez1 - (ez1 - ez0) * (rs.max() + 1) / h,
            ez1 - (ez1 - ez0) * rs.min() / h)


def content_box(doc, pid, field_thr=0.08, near_m=22.0):
    """(a)/(c) **共用**的内容框：自车 + 预测对象走廊 + 真实未来 + 近旁的概率场热区。

    两个面板共用同一个框，读者才能把 (c) 的热区对回 (a) 的安全圈；旧版 (c) 直接
    沿用 ego 居中的固定取景，exiD 的热区整块落在框外，看起来像"根本没有概率场"。

    热区**只纳入主走廊附近的那一片**（`near_m`）。场是对所有参与者算的，highD
    录像 06 里的 452 在**对向车道**以 38.5 m/s 反向行驶，3 s 预测走廊伸到 x=−120：
    物理上该算进场，但若让它参与取景，内容框会被撑成 248 m 宽、主车缩成一个像素。
    对向车道的热区落到画面外是正确的——它与本车道冲突无关。
    """
    ego = next(a for a in doc["agents"] if a["is_ego"])
    pm = doc["pred_meta"][pid]
    xs = [ego["x"], pm["pos"][0]]
    zs = [ego["z"], pm["pos"][1]]
    for m in doc["pred_conformal"][pid]:
        for x, z in m["xy"]:
            xs.append(float(x)); zs.append(float(z))
    for x, z in doc["truth"].get(pid) or []:
        xs.append(float(x)); zs.append(float(z))
    cx0, cx1 = min(xs) - near_m, max(xs) + near_m
    cz0, cz1 = min(zs) - near_m, max(zs) + near_m

    # 取景用**不动作基准 R0** 的热区（它比可保证场 A 大，包住 A 即可），
    # 这样 (c) 里 R0 的等值线不会被框出画面外。
    g = np.asarray(doc["field"].get("r0") or doc["field"]["grid"], dtype=float)
    fx0, fx1, fz0, fz1 = doc["field"]["extent"]
    rr, cc = np.where(g > field_thr)
    if len(rr):
        gx = fx0 + (fx1 - fx0) * cc / max(g.shape[1] - 1, 1)
        gz = fz0 + (fz1 - fz0) * rr / max(g.shape[0] - 1, 1)
        keep = (gx >= cx0) & (gx <= cx1) & (gz >= cz0) & (gz <= cz1)
        if keep.any():
            xs += [float(gx[keep].min()), float(gx[keep].max())]
            zs += [float(gz[keep].min()), float(gz[keep].max())]
    x0, x1 = min(xs) - PAD_M, max(xs) + PAD_M
    z0, z1 = min(zs) - PAD_M, max(zs) + PAD_M
    # 自车单独补一圈：exiD 148 正好落在走廊端点，按统一 PAD 会贴死在画框角上
    x0, x1 = min(x0, ego["x"] - EGO_PAD_M), max(x1, ego["x"] + EGO_PAD_M)
    z0, z1 = min(z0, ego["z"] - EGO_PAD_M), max(z1, ego["z"] + EGO_PAD_M)
    if x1 - x0 < MIN_SPAN_M:
        c = (x0 + x1) / 2; x0, x1 = c - MIN_SPAN_M / 2, c + MIN_SPAN_M / 2
    if z1 - z0 < MIN_SPAN_M:
        c = (z0 + z1) / 2; z0, z1 = c - MIN_SPAN_M / 2, c + MIN_SPAN_M / 2
    return x0, x1, z0, z1


def free_corners(doc, pid, fb, ds, win=(1 / 3, 1 / 3), n=2, exclude=()):
    """按"哪个角最空"给四角排序，供放大框 / 读数框落位。

    写死右下角会出事：exiD 的主车 148 恰好在走廊右下端点，放大框正好盖住它，
    读者就看不到主车了（用户反馈的「主车都看不到」有一半是这个原因）。
    这里把车辆（自车权重最高）、轨迹点、概率场热区都投到 axes 分数坐标上，
    数每个角的窗口里压了多少内容。

    `win` 必须传**该遮挡物的实际尺寸**（axes 分数）：rounD 的放大框占了面板
    37%×54%，而按默认 1/3 见方打分会认为左下角是空的，结果照样盖住主车 531。
    """
    x0, x1, z0, z1 = fb
    down = BG.y_is_down(ds)

    def frac(x, z):
        u = (x - x0) / max(x1 - x0, 1e-9)
        v = (z1 - z) / max(z1 - z0, 1e-9) if down else (z - z0) / max(z1 - z0, 1e-9)
        return u, v

    # 权重要能抗住**采样密度**差异：预测走廊被采成上百个点，若按点计数，
    # 它的总权重会轻松压过主车，于是打分认为"压住主车的那个角最空"。
    # 这里把轨迹/热区的贡献分别封顶，主车则给到足以一票否决的权重。
    pts = []   # (u, v, w)
    for a in doc["agents"]:
        pts.append(frac(a["x"], a["z"]) + (40.0 if a["is_ego"] else
                                           (12.0 if str(a["id"]) == pid else 1.0),))
    traj = []
    for m in doc["pred_conformal"][pid]:
        for x, z in m["xy"]:
            traj.append(frac(float(x), float(z)))
    for x, z in doc["truth"].get(pid) or []:
        traj.append(frac(float(x), float(z)))
    w_traj = 14.0 / max(len(traj), 1)      # 整条走廊合计至多 14 分
    pts += [p + (w_traj,) for p in traj]
    g = np.asarray(doc["field"]["grid"], dtype=float)
    fx0, fx1, fz0, fz1 = doc["field"]["extent"]
    rr, cc = np.where(g > 0.25)
    hot = [frac(fx0 + (fx1 - fx0) * c_ / max(g.shape[1] - 1, 1),
                fz0 + (fz1 - fz0) * r_ / max(g.shape[0] - 1, 1))
           for r_, c_ in zip(rr[::3], cc[::3])]
    w_hot = 14.0 / max(len(hot), 1)        # 热区合计也至多 14 分
    pts += [p + (w_hot,) for p in hot]

    corners = {"br": (1, 0), "bl": (0, 0), "tr": (1, 1), "tl": (0, 1)}
    wu, wv = float(win[0]), float(win[1])
    score = {}
    for k, (cu, cv) in corners.items():
        s = 0.0
        for u, v, w in pts:
            du = u if cu else 1 - u
            dv = v if cv else 1 - v
            if du > 1 - wu and dv > 1 - wv:
                s += w
        score[k] = s
    keys = [k for k in corners if k not in exclude]
    return sorted(keys, key=lambda k: (score[k], list(corners).index(k)))[:n]


def corner_xy(key, w, h, pad=.012):
    """角落代号 → (x, y) 左下角坐标（axes 或 figure 分数，取决于调用方）。"""
    x = (1 - pad - w) if key[1] == "r" else pad
    y = (1 - pad - h) if key[0] == "t" else pad
    return x, y


def fit_box(box, valid, want):
    """把内容框补齐到面板宽高比 `want`（=宽/高）—— **只放大，绝不缩小**。

    旧版在"纵向撑不开→改横向收紧"的分支里会把量程砍到比内容框还小，
    于是 exiD 的主车直接被裁出画面。这里改成：短边补齐后，只**平移中心**去贴合
    底图有效范围；若内容框本来就比底图大，宁可留黑边也不裁内容。
    """
    x0, x1, z0, z1 = box
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    hw, hh = (x1 - x0) / 2, (z1 - z0) / 2
    if hw / hh < want:
        hw = hh * want
    else:
        hh = hw / want
    bx0, bx1, bz0, bz1 = valid
    if 2 * hw <= bx1 - bx0:
        cx = min(max(cx, bx0 + hw), bx1 - hw)
    if 2 * hh <= bz1 - bz0:
        cz = min(max(cz, bz0 + hh), bz1 - hh)
    return cx - hw, cx + hw, cz - hh, cz + hh


TOP_IN = .62                     # 标题留白（英寸）
# 底部留白（图例+图注）。横排时图例排两行（4 条图例单行会撞上 (b) 的 x 轴标签），
# 所以要比竖排多留一行的高度。
BOT_IN_WIDE, BOT_IN_ROW = 1.18, 1.46
GAP_IN = .82                     # 竖排行间距：须容下 (b) 的 x 轴标签 + (c) 的标题
B_H_IN = 2.70                    # 竖排时 (b) 曲线图的固定高度


def _cell_span(total, ratios, space):
    """gridspec 在给定总长下，每个单元的实际长度（matplotlib 的间距口径：
    间距 = space × 单元平均长度）。用来**解析地**反解图幅，不必反复建图试。"""
    n = len(ratios)
    u = total / (sum(ratios) + (n - 1) * space * sum(ratios) / n)
    return [r * u for r in ratios]


def _layout(ar):
    """按内容框宽高比选版式，并**解析地**定出图幅，使地图面板恰好是该宽高比。

    旧实现靠迭代建图量尺寸，且竖排时 (b) 的高度与地图面板按比例联动——地图一高，
    (b) 跟着被撑成一整页，(a)(c) 之间全是空白。现在 (b) 固定 2.7 in。
    """
    wide = ar >= WIDE_AR
    if wide:
        figw = 11.0
        left, right = .075, .885
        pw = (right - left) * figw
        map_h = min(max(pw / max(ar, 1e-6), 1.05), 4.2)
        figh = TOP_IN + BOT_IN_WIDE + 2 * map_h + B_H_IN + 2 * GAP_IN
        rows = [map_h, B_H_IN, map_h]
    else:
        figw = 12.2
        left, right = .05, .93
        ratios, wsp = [1.15, .82, 1.15], .20
        pw = _cell_span((right - left) * figw, ratios, wsp)[0]
        map_h = min(max(pw / max(ar, 1e-6), 1.6), 6.4)
        figh = TOP_IN + BOT_IN_ROW + map_h
        rows = None
    return wide, figw, float(figh), rows


def _build(figw, figh, wide, rows=None):
    """建图并返回 (fig, [三个 gridspec 单元], 几何信息)。

    边距用**英寸**换算成比例，这样改图高时上下留白不会跟着变形。
    """
    fig = plt.figure(figsize=(figw, figh))
    left, right = (.075, .885) if wide else (.05, .93)
    top = 1 - TOP_IN / figh
    bot_in = BOT_IN_WIDE if wide else BOT_IN_ROW
    bottom = bot_in / figh
    if wide:
        rows = rows or [1.0, 1.25, 1.0]
        grid = fig.add_gridspec(3, 1, left=left, right=right, top=top,
                                bottom=bottom, height_ratios=rows,
                                hspace=GAP_IN / (sum(rows) / len(rows)))
        cells = [grid[0, 0], grid[1, 0], grid[2, 0]]
    else:
        grid = fig.add_gridspec(1, 3, left=left, right=right, top=top,
                                bottom=bottom, width_ratios=[1.15, .82, 1.15],
                                wspace=.20)
        cells = [grid[0, 0], grid[0, 1], grid[0, 2]]
    return fig, cells, dict(left=left, right=right, top=top, bottom=bottom,
                            top_in=TOP_IN, bot_in=bot_in)


def plate(ds="rounD", case=1, participant=None):
    doc = json.loads((ROOT / "runs" / "paper"
                      / ("qtp_plate_%s_%d.json" % (ds, case))).read_text("utf8"))
    dt = float(doc["dt"])
    pid = str(participant) if participant else pick_participant(doc)

    catalog = ROOT / "highD_inD_exiD_rounD" / (ds + "-dataset")
    dd = next(catalog.rglob("%02d_recordingMeta.csv" % doc["recording"])).parent
    img, extent = BG.load(ds, doc["recording"], str(dd))
    valid = valid_extent(img, extent)
    box = content_box(doc, pid)

    wide, figw, figh, rows = _layout((box[1] - box[0]) / (box[3] - box[2]))
    fig, cells, geo = _build(figw, figh, wide, rows)
    ego = next(a for a in doc["agents"] if a["is_ego"])

    def frame(ax):
        bb = ax.get_position()
        want = (bb.width * figw) / (bb.height * figh)
        return fit_box(box, valid, want)

    def base_map(ax, fb):
        ax.imshow(np.asarray(img)[..., :3] * .55, extent=extent, origin="upper",
                  zorder=0)
        x0, x1, z0, z1 = fb
        ax.set(xlim=(x0, x1), xticks=[], yticks=[],
               ylim=((z1, z0) if BG.y_is_down(ds) else (z0, z1)))
        ax.set_aspect("equal", adjustable="box")

    def cars(ax, fb, label_all=True):
        x0, x1, z0, z1 = fb
        for a in doc["agents"]:
            is_p = str(a["id"]) == pid
            S.obb(ax, a["x"], a["z"], a["yaw"], max(.5, a["l"]), max(.4, a["w"]),
                  "#ffce59" if a["is_ego"] else ("#f09a63" if is_p else "#a4c7dd"),
                  "#1f2b33", .6, zorder=12)
            key = a["is_ego"] or is_p
            if (label_all or key) and x0 < a["x"] < x1 and z0 < a["z"] < z1:
                lab = ("主车 %d" % a["id"]) if a["is_ego"] else (
                    ("预测对象 %d" % a["id"]) if is_p else str(a["id"]))
                # 贴近取景框边缘的标签往框内侧翻，否则被裁掉
                dy = 4.2 if (a["z"] - z0) > .10 * (z1 - z0) else -8.0
                if BG.y_is_down(ds):
                    dy = 4.2 if (z1 - a["z"]) > .10 * (z1 - z0) else -8.0
                t = ax.annotate(lab, (a["x"], a["z"]), xytext=(0, dy),
                                textcoords="offset points", ha="center",
                                color="white", clip_on=True, zorder=16,
                                fontsize=7.4 if key else 6.2,
                                weight="bold" if key else "normal")
                t.set_path_effects(S.halo(1.5))

    # ---------------- (a) 多模态预测 + 高斯安全圈
    ax = fig.add_subplot(cells[0])
    fb = frame(ax)
    base_map(ax, fb)
    modes = doc["pred_conformal"][pid]
    order = sorted(range(len(modes)), key=lambda i: modes[i]["prob"])

    def draw_rings(tgt, lw_scale=1.0, every=1):
        """逐步 1σ 椭圆 + 轨迹线。椭圆画在轨迹**之上**：旧版压在白线下面，
        末端 1σ 直径不到 2 m、在 100 m 量程里本就只有两三个像素，再被盖住就全丢了。"""
        for i in order:
            m = modes[i]
            xy = np.asarray(m["xy"], dtype=float)
            if m["cov"]:
                for t in range(0, len(m["cov"]), every):
                    ww, hh, ang = ellipse(m["cov"][t], k=1.0)
                    tgt.add_patch(patches.Ellipse(
                        (xy[t, 0], xy[t, 1]), ww, hh, angle=ang, fc=C_RING,
                        ec="none", alpha=.14 + .40 * m["prob"], zorder=8))
            ln, = tgt.plot(xy[:, 0], xy[:, 1], color="#ffffff",
                           lw=(.45 + 1.7 * m["prob"]) * lw_scale, alpha=.85,
                           zorder=6)
            ln.set_path_effects(S.halo(1.4))
            if m["cov"]:
                for t in range(0, len(m["cov"]), every):
                    ww, hh, ang = ellipse(m["cov"][t], k=1.0)
                    tgt.add_patch(patches.Ellipse(
                        (xy[t, 0], xy[t, 1]), ww, hh, angle=ang, fc="none",
                        ec=C_RING_E, lw=.5 * lw_scale,
                        alpha=.35 + .45 * m["prob"], zorder=9))

    draw_rings(ax, every=1)
    gt = np.asarray(doc["truth"][pid], dtype=float)
    if gt.size:
        ln, = ax.plot(gt[:, 0], gt[:, 1], color=C_TRUE, lw=2.0, zorder=10)
        ln.set_path_effects(S.halo(2.4))
        ax.scatter(gt[-1, 0], gt[-1, 1], s=42, marker="*", c=C_TRUE,
                   edgecolors="white", lw=.6, zorder=11)
    cars(ax, fb)

    # 放大框与读数框分别占用**最空的两个角**，谁都别压着主车。
    # 放大框先选（它大、按自身尺寸打分），读数框再从剩下的角里挑。
    used = _zoom_inset(fig, ax, doc, pid, modes, order, gt, ds, fb)
    err = pred_error(modes, doc["truth"][pid], doc["fps"], dt)
    if err:
        k = free_corners(doc, pid, fb, ds, win=(.45, .13), n=1,
                         exclude=(used,) if used else ())[0]
        tx, ty = corner_xy(k, 0, 0, pad=.015)
        ax.text(tx, ty, "minADE %.2f m · minFDE %.2f m" % (err[1], err[2]),
                transform=ax.transAxes, zorder=30, fontsize=7.8, color="#13181a",
                ha="right" if k[1] == "r" else "left",
                va="top" if k[0] == "t" else "bottom",
                bbox=dict(boxstyle="square,pad=.3", fc="white", ec="#9aa4a8",
                          lw=.5, alpha=.92))

    ax.set_title("(a) QTP 多模态预测与 1σ 安全圈", fontsize=10.4, weight="bold", pad=6)

    # ---------------- (b) 共形校准前后的圈半径
    ax = fig.add_subplot(cells[1])
    t_r, r_raw = radius_series(doc["pred_raw"][pid], dt)
    _, r_cal = radius_series(doc["pred_conformal"][pid], dt)
    ax.plot(t_r, r_raw, color=C_RAW, lw=1.9, label="校准前（模型 σ）")
    ax.plot(t_r, r_cal, color=C_CAL, lw=1.9, label="校准后（共形半径）")
    ax.fill_between(t_r, r_raw, r_cal, color="#cfe0ea", lw=0, zorder=1)
    ax.set(xlabel="预测时域 / s", ylabel="等效安全圈半径 / m",
           xlim=(t_r[0], t_r[-1]),
           ylim=(0, max(float(np.max(r_cal)), float(np.max(r_raw))) * 1.18))
    _k = r_cal[-1] / max(r_raw[-1], 1e-6)
    ax.annotate("×%.2f" % _k, (t_r[-1], (r_raw[-1] + r_cal[-1]) / 2),
                xytext=(-24, 0), textcoords="offset points", fontsize=9.2,
                color="#2b3a42", weight="bold")
    S.tidy(ax)
    ax.tick_params(labelsize=8, pad=1)
    ax.legend(loc="upper left", fontsize=7.8, frameon=False)
    ax.set_title("(b) 共形校准重标定安全圈（末端 ×%.2f）" % _k,
                 fontsize=10.4, weight="bold", pad=6)

    # ---------------- (c) 由安全圈积分出的自车接触概率场
    ax = fig.add_subplot(cells[2])
    fb_c = frame(ax)
    base_map(ax, fb_c)
    f = doc["field"]
    g = np.asarray(f["grid"])
    xlo, xhi, zlo, zhi = f["extent"]
    dx = (xhi - xlo) / max(g.shape[1] - 1, 1)
    dz = (zhi - zlo) / max(g.shape[0] - 1, 1)
    ax.imshow(g, extent=[xlo - dx / 2, xhi + dx / 2, zlo - dz / 2, zhi + dz / 2],
              origin="lower", cmap=HEAT, vmin=0, vmax=1, interpolation="bicubic",
              interpolation_stage="data", alpha=.90, zorder=1)
    # 叠一条"不动作"基准 R0 的等值线：可保证场自己看不出"躲开了多少"，
    # 有了这条线，R0 包住而 A 没包住的那一圈就是**可规避余量**。
    r0 = np.asarray(f["r0"]) if f.get("r0") else None
    _pct_a = 100.0 * float((g > .5).mean())
    _pct_r0 = 100.0 * float((r0 > .5).mean()) if r0 is not None else _pct_a
    if r0 is not None:
        zz, xx = np.meshgrid(
            np.linspace(zlo, zhi, r0.shape[0]),
            np.linspace(xlo, xhi, r0.shape[1]), indexing="ij")
        # contour 的 linestyles 不认 `(offset, (on, off))` 这种 Line2D dash 写法，
        # 只能给 'dashed' 之类的名字，细调虚线节奏要用 set_dashes。
        cs = ax.contour(xx, zz, r0, levels=[.5], colors="#ffffff",
                        linewidths=1.0, linestyles="dashed", zorder=6)
        # matplotlib ≥3.8 起 ContourSet 自己就是 Artist，不再有 .collections
        for c_ in (getattr(cs, "collections", None) or [cs]):
            c_.set_dashes([(0, (4.0, 2.2))])
            c_.set_path_effects(S.halo(1.8))
    cars(ax, fb_c)
    kc = free_corners(doc, pid, fb_c, ds, win=(.40, .12), n=1)[0]
    tx, ty = corner_xy(kc, 0, 0, pad=.015)
    ax.text(tx, ty, "峰值 A=%.2f · 分辨率 %.1f m" % (float(g.max()), f["res_m"]),
            transform=ax.transAxes, fontsize=7.6, color="#13181a", zorder=30,
            ha="right" if kc[1] == "r" else "left",
            va="top" if kc[0] == "t" else "bottom",
            bbox=dict(boxstyle="square,pad=.28", fc="white", ec="#9aa4a8",
                      lw=.5, alpha=.92))
    ax.set_title("(c) 安全圈积分 → 可保证场 A(x)=min_u P_hit", fontsize=10.4,
                 weight="bold", pad=6)

    cb_pos = ax.get_position()
    bar = fig.add_axes([min(.955, cb_pos.x1 + .012),
                        cb_pos.y0 + cb_pos.height * .18,
                        .0085, cb_pos.height * .6])
    fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap=HEAT),
                 cax=bar, ticks=[0, .5, 1])
    bar.tick_params(labelsize=6.6, pad=1.5)
    bar.set_title("可保证\nA(x)", fontsize=6.8, pad=4, color="#445156")

    # ---------------- 标题 / 图例 / 图注（位置按英寸换算，图高变动时不跑偏）
    lx = geo["left"]
    fig.text(lx, 1 - .16 / figh,
             "%s 录像 %02d · 主车 %d · 预测对象 %s · 预测时域 %.0f s · 未知质量 p_u=%.2f"
             % (ds, doc["recording"], doc["ego"], pid, doc["horizon_s"],
                doc["pred_meta"][pid]["p_unknown"]),
             ha="left", va="top", fontsize=11.6, weight="bold", color="#39454a")

    fig.legend(handles=[
        Line2D([], [], color="#ffffff", lw=2.2, label="预测模态（线宽=模态概率）"),
        patches.Patch(fc=C_RING, alpha=.45, ec=C_RING_E, label="1σ 安全圈"),
        Line2D([], [], color=C_TRUE, lw=2.0, label="真实未来轨迹"),
        Line2D([], [], color="#6b7a82", lw=1.0, ls=(0, (4, 2.2)),
               label="(c) 不动作基准 R0=0.5 等值线"),
    ], loc="lower left",
       bbox_to_anchor=(lx, (geo["bot_in"] - (.30 if wide else .56)) / figh),
       ncol=4 if wide else 2, frameon=False, fontsize=8.2)

    # 共形不总是"撑大"：它按该分组的经验分位数重标定，模型在本组偏保守时会收窄。
    # exiD 实测 ×0.79。写死"撑大"会与图直接矛盾。
    _dir = "撑大" if _k >= 1.0 else "收窄"
    note = ("(a) 预测输出不是一条线，而是逐步高斯：近端窄、远端宽，并沿运动方向拉长；"
            "星号为真实终点，角落放大框按真实比例展示末端 1σ 圈（含比例尺）。"
            "(b) 共形层按有限样本覆盖保证重标定圈半径（本例末端 ×%.2f，即%s）"
            "——换来的是可证伪的覆盖率，而非一味更小或更大的 σ。"
            "(c) 把各模态的圈按概率加权、沿时域取并集，再对自车允许的机动取最优，"
            "得到可保证场 A(x)=min_u P_hit(x,u)：自车若位于该处，至少存在一个动作把"
            "接触概率压到这个值——03 求解器判定可规避性用的正是同一个量。"
            "虚线是不动作基准 R0=0.5 的等值线，它与红区之间的落差即可规避余量"
            "（本例 R0>0.5 占 %.1f%% → A>0.5 占 %.1f%%）。两幅地图共用取景。"
            % (_k, _dir, _pct_r0, _pct_a))
    wrap = int((geo["right"] - geo["left"]) * figw * 11.2)
    for k, ln_ in enumerate(reversed(textwrap.wrap(note, wrap))):
        fig.text(lx, (.14 + k * .185) / figh, ln_, fontsize=7.6, color="#5a6469")

    OUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT / ("QTP预测与安全场_%s.png" % ds), dpi=300, facecolor="white")
    plt.close(fig)
    print("出图 QTP预测与安全场_%s （%s，%.1f×%.1f in）"
          % (ds, "竖排" if wide else "横排", figw, figh), flush=True)


def _zoom_inset(fig, ax, doc, pid, modes, order, gt, ds, fb):
    """(a) 的末端放大框：按真实比例放大主模态末端的 1σ 圈，带比例尺与引线。

    返回它占用的角（供读数框避让），放不下时返回 None。
    """
    top = max(range(len(modes)), key=lambda i: modes[i]["prob"])
    m = modes[top]
    if not m["cov"]:
        return None
    xy = np.asarray(m["xy"], dtype=float)
    ww, hh, _ = ellipse(m["cov"][-1], k=1.0)
    r = max(ww, hh) / 2.0
    # 放大窗口：容得下末端圈与它前几步，这样"近端窄→远端宽"在框里也看得到
    span = max(3.2 * r, 4.0)
    cx, cz = float(xy[-1, 0]), float(xy[-1, 1])
    # 主图里框出被放大的区域
    rect = patches.Rectangle((cx - span, cz - span), 2 * span, 2 * span,
                             fc="none", ec="#ffffff", lw=.9, ls=(0, (3, 2)),
                             alpha=.85, zorder=25)
    ax.add_patch(rect)

    # 放大框按**英寸**定尺寸再换算回图比例——按 axes 分数算会在扁面板上塌成一条缝
    # （highD 的 (a) 只有 1.3 in 高，0.46×height 根本放不下）。
    fw_in, fh_in = fig.get_figwidth(), fig.get_figheight()
    bb = ax.get_position()
    pw_in, ph_in = bb.width * fw_in, bb.height * fh_in
    # 高度占比必须 < 0.5，否则上下两个角的探测窗口在面板中部重叠，
    # 位于中线附近的主车会被判成"同时在上角也在下角"，哪个角都躲不开。
    side = min(1.30, .32 * pw_in, .44 * ph_in)
    if side < .62:               # 面板太扁，放不下就不画（宁可没有也别糊一团）
        return None
    # 按放大框的**实际占比**给四角打分，再挑最空的那个
    corner = free_corners(doc, pid, fb, ds,
                          win=(side / pw_in + .03, side / ph_in + .03), n=1)[0]
    iw, ih = side / fw_in, side / fh_in
    gx = (bb.x1 - iw - .006) if corner[1] == "r" else (bb.x0 + .006)
    gy = (bb.y1 - ih - .006) if corner[0] == "t" else (bb.y0 + .006)
    iax = fig.add_axes([gx, gy, iw, ih], zorder=28)
    # 放大尺度（几米）上底图已没有可辨信息，用深色底衬托浅蓝圈即可
    iax.set_facecolor("#1a2127")
    for i in order:
        mm = modes[i]
        pxy = np.asarray(mm["xy"], dtype=float)
        if mm["cov"]:
            for t in range(0, len(mm["cov"])):
                a_, b_, g_ = ellipse(mm["cov"][t], k=1.0)
                iax.add_patch(patches.Ellipse(
                    (pxy[t, 0], pxy[t, 1]), a_, b_, angle=g_, fc=C_RING,
                    ec=C_RING_E, lw=.45, alpha=.16 + .42 * mm["prob"], zorder=4))
        iax.plot(pxy[:, 0], pxy[:, 1], color="#ffffff",
                 lw=.5 + 1.5 * mm["prob"], alpha=.9, zorder=6)
    if gt.size:
        iax.plot(gt[:, 0], gt[:, 1], color=C_TRUE, lw=1.8, zorder=8)
        iax.scatter(gt[-1, 0], gt[-1, 1], s=30, marker="*", c=C_TRUE,
                    edgecolors="white", lw=.5, zorder=9)
    iax.set(xlim=(cx - span, cx + span), xticks=[], yticks=[],
            ylim=((cz + span, cz - span) if BG.y_is_down(ds)
                  else (cz - span, cz + span)))
    iax.set_aspect("equal", adjustable="box")
    for s in iax.spines.values():
        s.set(color="#ffffff", linewidth=.9)

    # 比例尺：放大框里唯一能说明"这圈到底多大"的东西
    nice = [.5, 1, 2, 5, 10]
    bar_m = min(nice, key=lambda v: abs(v - span * .6))
    bx = cx - span + .10 * 2 * span
    bz = (cz + span - .12 * 2 * span) if BG.y_is_down(ds) \
        else (cz - span + .12 * 2 * span)
    iax.plot([bx, bx + bar_m], [bz, bz], color="white", lw=1.8,
             solid_capstyle="butt", zorder=12)
    t = iax.annotate("%g m" % bar_m, ((bx + bx + bar_m) / 2, bz),
                     xytext=(0, 3), textcoords="offset points", ha="center",
                     va="bottom", color="white", fontsize=6.6, zorder=13)
    t.set_path_effects(S.halo(1.4))
    t = iax.annotate("末端 1σ 放大", (.5, .975), xycoords="axes fraction",
                     ha="center", va="top", color="white", fontsize=6.8,
                     weight="bold", zorder=13)
    t.set_path_effects(S.halo(1.5))
    # 引线：从主图的框连到放大框朝向主图的那个角
    anchor = (0 if corner[1] == "r" else 1, 1 if corner[0] == "b" else 0)
    fig.add_artist(patches.ConnectionPatch(
        xyA=(cx, cz), coordsA=ax.transData,
        xyB=anchor, coordsB=iax.transAxes,
        color="#ffffff", lw=.6, ls=(0, (2.5, 2.5)), alpha=.55, zorder=27))
    return corner


if __name__ == "__main__":
    plate(sys.argv[1] if len(sys.argv) > 1 else "rounD",
          int(sys.argv[2]) if len(sys.argv) > 2 else 1,
          sys.argv[3] if len(sys.argv) > 3 else None)
