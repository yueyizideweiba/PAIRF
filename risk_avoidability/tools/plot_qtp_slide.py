#!/usr/bin/env python
"""PPT 用 QTP 框架页（2800×1250）：输入 / 编码器 / 解码器 / 预测结果。

预测结果用**真实窗口**画出来（rounD 录像 04 · 帧 22174 · 目标车 523，由
`tools/export_qtp_case.py` 导出），并把解码器两个头的输出同时画在图上：

  * 分类头 → 每条模态线的线宽 ∝ 模态权重；右下角给出七类概率条形图。
  * 分位数头 → 每条模态线外套 q05–q95 位置色带，半宽随时域增长；
    右下角给出半宽–时域曲线。
  * 灰虚线是匀速基线，模态 = 基线 + 有界残差，用来说明"残差"叠加在哪。

车辆用 `docs/修订图件/车辆素材/*.png` 的俯视素材（白色背景已抠掉），
按目标/邻车的真实尺寸与朝向摆放。

用法：
    python tools/export_qtp_case.py --target 523        # 先导出案例
    python tools/plot_qtp_slide.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patches  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402
from PIL import Image  # noqa: E402

from experiments import dataset_registry as REG  # noqa: E402
from experiments.viz import background as BG  # noqa: E402

plt.rcParams.update({"font.family": "Noto Sans CJK JP",
                     "axes.unicode_minus": False, "svg.fonttype": "none"})

W_IN, H_IN = 11.51, 5.14          # 放进 PPT 后的真实尺寸
DPI = 243.27                       # → 2800 × 1250 px
UH = 100 * H_IN / W_IN

INK, BODY, GREY = "#1c2429", "#2f373b", "#6b7478"
HEAD_BLUE, HEAD_GREEN, BOX_EC = "#204b70", "#087768", "#2f668b"
SKY, MINT, WHITE = "#dcecf6", "#e9f0db", "#ffffff"

# 按权重从高到低给三条模态上色（与"模态 x"的编号无关，图例里写清楚编号）
RANK_COLOR = ["#3f7d3f", "#c08f24", "#2b8fb5"]
Z95 = 1.6449

CASE = ROOT / "runs" / "paper" / "slide_qtp_case_523.json"
SPRITE_DIR = ROOT / "docs" / "修订图件" / "车辆素材"
SPRITES = {k: np.asarray(Image.open(SPRITE_DIR / (k + ".png")).convert("RGBA"))
           for k in ("蓝", "绿", "黄", "银", "橙红")}


# ------------------------------------------------------------------ 数据
def load_case(path: Path):
    d = json.loads(path.read_text("utf8"))
    d["modes"] = sorted(d["modes"], key=lambda m: -m["prob"])
    for m in d["modes"]:
        m["xy"] = np.asarray(m["xy"], dtype=float)
        m["cov"] = np.asarray(m["cov"], dtype=float)
        m["hw"] = band_halfwidth(m["xy"], m["cov"])
    return d


def band_halfwidth(xy, cov):
    """沿轨迹法向取 q05–q95 半宽（cov 为世界系 xx, xz, zz）。"""
    tang = np.gradient(xy, axis=0)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    C = np.stack([np.stack([cov[:, 0], cov[:, 1]], axis=1),
                  np.stack([cov[:, 1], cov[:, 2]], axis=1)], axis=1)
    var = np.einsum("ki,kij,kj->k", nrm, C, nrm)
    return Z95 * np.sqrt(np.maximum(var, 0.0))


# ------------------------------------------------------------------ 版面
class Plate:
    def __init__(self):
        self.fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, 100), ylim=(UH, 0))
        self.ax.axis("off")
        self.fig.patch.set_facecolor(WHITE)

    def text(self, x, y, t, fs=9, **kw):
        kw.setdefault("ha", "left")
        kw.setdefault("va", "center")
        kw.setdefault("color", BODY)
        return self.ax.text(x, y, t, fontsize=fs, **kw)

    def rect(self, x, y, w, h, fc=WHITE, ec=BOX_EC, lw=1.0, ls="-", **kw):
        self.ax.add_patch(patches.Rectangle((x, y), w, h, fc=fc, ec=ec,
                                            lw=lw, ls=ls, **kw))

    def panel(self, x, y, w, h, head, fc_head):
        self.rect(x, y, w, h, WHITE, "#9aa4a8", 0.9)
        self.rect(x, y, w, 3.05, fc_head, fc_head, 0)
        self.text(x + 1.5, y + 1.6, head, 13.2, color=WHITE, weight="bold")

    def blocked(self, x, y, w, h, title, sub=None, fc=SKY, ec=BOX_EC,
                tc=HEAD_BLUE, fs=10.4):
        self.rect(x, y, w, h, fc, ec, 1.0)
        if sub:
            self.text(x + w / 2, y + h * 0.34, title, fs, ha="center",
                      color=tc, weight="bold")
            self.text(x + w / 2, y + h * 0.72, sub, fs - 1.0, ha="center",
                      color=BODY)
        else:
            self.text(x + w / 2, y + h / 2, title, fs, ha="center",
                      color=tc, weight="bold")

    def arrow(self, p0, p1, c="#39424a", lw=1.1):
        self.ax.annotate("", xy=p1, xytext=p0,
                         arrowprops=dict(arrowstyle="-|>", color=c, lw=lw,
                                         shrinkA=0, shrinkB=0, mutation_scale=10))

    def wire(self, *pts, c="#39424a", lw=1.1):
        for a, b in zip(pts[:-1], pts[1:]):
            self.ax.plot([a[0], b[0]], [a[1], b[1]], c=c, lw=lw)

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x / 100, (UH - y - h) / UH, w / 100, h / UH])


def sprite(ax, key, x, y, yaw, L, W, z=6):
    """俯视车素材：素材车头朝 -x，按 (x, y, yaw) 摆放。"""
    img = SPRITES[key]
    trans = (Affine2D().rotate_deg(np.degrees(yaw) + 180.0).translate(x, y)
             + ax.transData)
    ax.imshow(img, extent=(-L / 2, L / 2, -W / 2, W / 2), transform=trans,
              zorder=z, interpolation="bilinear")


def fit_view(points, ratio, pad=0.12, min_w=24.0):
    """把点云装进给定宽高比的视窗，并保证不小于 min_w 米宽。"""
    p = np.asarray(points, dtype=float)
    lo, hi = p.min(0), p.max(0)
    span = np.maximum(hi - lo, 1.0)
    span[0] = max(span[0], min_w)
    span[1] = max(span[1], min_w / ratio)
    center = (lo + hi) / 2
    span *= 1 + 2 * pad
    if span[0] / span[1] < ratio:
        span[0] = span[1] * ratio
    else:
        span[1] = span[0] / ratio
    return (center[0] - span[0] / 2, center[0] + span[0] / 2,
            center[1] - span[1] / 2, center[1] + span[1] / 2)


def centered_view(x, y, ratio, width):
    """以 (x, y) 为中心、给定宽度与宽高比的固定视窗。"""
    h = width / ratio
    return (x - width / 2, x + width / 2, y - h / 2, y + h / 2)


def map_axes(ax, img, ext, view):
    x0, x1, y0, y1 = view
    arr = np.array(img[..., :3], dtype=float)
    if arr.max() > 2.0:                      # 有的底图是 0–255
        arr /= 255.0
    void = arr.max(2) < 0.03                 # 瓦片覆盖范围之外
    arr[void] = (0.945, 0.945, 0.935)
    ax.imshow(arr, extent=ext, origin="upper", zorder=0)
    ax.set(xlim=(x0, x1), ylim=(y0, y1))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ------------------------------------------------------------------ 各面板
def draw_input(p, img, ext, case):
    x, y, w, h = 1.2, 1.2, 29.6, 22.4
    p.panel(x, y, w, h, "输入    多车历史轨迹", HEAD_BLUE)
    ax = p.axes(x + 1.2, y + 3.7, w - 2.4, 13.6)
    ax.set_facecolor(WHITE)
    tx, ty = case["target_state"]["pos"]
    view = centered_view(tx, ty, 27.2 / 13.6, 36.0)
    map_axes(ax, img, ext, view)
    for tid, n in case["neighbors"].items():
        if not (view[0] < n["pos"][0] < view[1] and view[2] < n["pos"][1] < view[3]):
            continue
        if not (3.0 < n["l"] < 8.0):
            continue
        sprite(ax, "银", n["pos"][0], n["pos"][1], n["yaw"], n["l"], n["w"], z=5)
    hist = np.asarray(case["history"])
    ax.plot(hist[:, 0], hist[:, 1], c="white", lw=2.2, solid_capstyle="round", zorder=7)
    ts = case["target_state"]
    sprite(ax, "蓝", ts["pos"][0], ts["pos"][1], ts["yaw"], ts["l"], ts["w"], z=8)
    p.text(x + 1.4, y + 19.5, "%s %02d · 帧 %d"
           % (case["dataset"], case["recording"], case["frame"]), 11.2,
           color=HEAD_BLUE, weight="bold")
    p.text(x + 1.4, y + 21.6, "以蓝色 %d 为预测目标。" % case["target"], 10.0)


def draw_encoder(p):
    x, y, w, h = 32.2, 1.2, 34.2, 22.4
    p.panel(x, y, w, h, "编码器    时间与交互", HEAD_BLUE)
    p.text(x + 1.4, y + 5.2, "各车共享三层因果卷积", 10.2, weight="bold",
           color=HEAD_BLUE)
    bw, bh, gap = 8.4, 4.4, 2.1
    xs = [x + 1.6 + i * (bw + gap) for i in range(3)]
    for i, (bx, lab) in enumerate(zip(xs, ("d = 1", "d = 2", "d = 4"))):
        p.blocked(bx, y + 6.6, bw, bh, lab, fs=11.4)
        if i < 2:
            p.arrow((bx + bw + 0.2, y + 8.8), (bx + bw + gap - 0.2, y + 8.8))
    p.text(x + 1.4, y + 13.0, "取各车的末帧特征", 10.0)
    p.arrow((xs[2] + bw / 2, y + 11.0), (xs[2] + bw / 2, y + 14.0))
    p.blocked(x + 1.6, y + 14.2, w - 3.4, 5.3, "四头交叉注意力",
              "目标车作查询，入边消息提供键和值。", fc=SKY, fs=11.0)
    p.text(x + 1.4, y + 21.3, "目标车特征与注意力输出融合为 h。", 9.8)
    p.arrow((x + w - 0.1, y + 8.8), (x + w + 3.4, y + 8.8))


def draw_decoder(p):
    x, y, w, h = 67.9, 1.2, 30.9, 22.4
    p.panel(x, y, w, h, "解码器    两个并行输出头", HEAD_GREEN)
    p.text(x + 1.3, y + 5.4, "共享特征 h", 10.4, weight="bold", color=HEAD_BLUE)
    trunk = x + 2.0
    p.wire((trunk, y + 6.4), (trunk, y + 15.3))
    p.arrow((trunk, y + 7.6), (x + 3.6, y + 7.6))
    p.arrow((trunk, y + 15.0), (x + 3.6, y + 15.0))
    p.blocked(x + 3.8, y + 5.9, w - 5.4, 3.5, "模态分类 → 七类概率", fc=MINT,
              ec=HEAD_GREEN, tc=HEAD_GREEN, fs=10.6)
    p.text(x + 4.6, y + 11.2, "6 个可学习查询", 9.6, weight="bold", color=HEAD_BLUE)
    p.blocked(x + 3.8, y + 13.1, w - 5.4, 3.7, "查询融合 → 位置分位数残差",
              fc=SKY, fs=10.4)
    p.arrow((x + w / 2 + 1.0, y + 9.4), (x + w / 2 + 1.0, y + 12.9))
    p.text(x + 1.3, y + 18.2, "叠加运动学基线并排序分位数。", 9.8)


def draw_prediction(p, case, img, ext):
    modes, shown = case["modes"], case["modes"][:3]
    p.text(1.2, 25.1, "预测结果", 14.4, color=HEAD_BLUE, weight="bold")
    p.text(11.6, 25.2, "同一帧的模型输出，六个模态中画出权重最高的三条。",
           9.8, color=BODY)

    mx, my, mw, mh = 1.2, 27.0, 32.6, 16.4
    ax = p.axes(mx, my, mw, mh)
    ax.set_facecolor(WHITE)
    ts = case["target_state"]
    ex, ez = ts["pos"]
    hl = float(ts["l"])
    pts = (np.asarray(case["history"]).tolist() + np.asarray(case["future"]).tolist()
           + [m["xy"][-1].tolist() for m in shown]
           + [[ex - hl, ez - hl], [ex + hl, ez + hl]])
    view = fit_view(pts, mw / mh, pad=0.22, min_w=17.0)
    map_axes(ax, img, ext, view)

    # 色带（分位数头）
    for k, m in enumerate(shown):
        col = RANK_COLOR[k]
        tang = np.gradient(m["xy"], axis=0)
        nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        hw = m["hw"]
        a, b = m["xy"] + nrm * hw[:, None], m["xy"] - nrm * hw[:, None]
        ax.fill(np.r_[a[:, 0], b[::-1, 0]], np.r_[a[:, 1], b[::-1, 1]],
                color=col, alpha=0.24, lw=0, zorder=2)
        ax.plot(a[:, 0], a[:, 1], color=col, lw=0.5, alpha=0.55, zorder=2)
        ax.plot(b[:, 0], b[:, 1], color=col, lw=0.5, alpha=0.55, zorder=2)

    # 匀速基线（残差叠加的起点）
    vx, vz = ts.get("vel", [0, 0])
    tt = np.arange(1, 16) * 0.2
    ax.plot(ex + vx * tt, ez + vz * tt, ls=(0, (3, 2)), lw=1.0,
            color="#f2f2f2", alpha=0.95, zorder=3)
    ax.plot(ex + vx * tt, ez + vz * tt, ls=(0, (3, 2)), lw=0.55,
            color="#5d6569", alpha=0.9, zorder=3)

    # 模态均值（分类头：线宽 ∝ 权重）
    for k, m in enumerate(shown):
        col = RANK_COLOR[k]
        ax.plot(np.r_[ex, m["xy"][:, 0]], np.r_[ez, m["xy"][:, 1]], color=col,
                lw=0.9 + 11 * m["prob"], solid_capstyle="round", zorder=4)
        ax.plot(m["xy"][-1, 0], m["xy"][-1, 1], "o", ms=4.4, mfc="white",
                mec=col, mew=1.3, zorder=5)

    hist = np.asarray(case["history"])
    fut = np.asarray(case["future"])
    ax.plot(hist[:, 0], hist[:, 1], color="white", lw=3.0,
            solid_capstyle="round", zorder=6)
    ax.plot(hist[:, 0], hist[:, 1], color="#22303a", lw=1.5,
            solid_capstyle="round", zorder=6)
    ax.plot(np.r_[ex, fut[:, 0]], np.r_[ez, fut[:, 1]], color="white", lw=2.6,
            ls=(0, (4.2, 2.6)), zorder=6)
    ax.plot(np.r_[ex, fut[:, 0]], np.r_[ez, fut[:, 1]], color="#22303a", lw=1.1,
            ls=(0, (4.2, 2.6)), zorder=6)

    for tid, col in (("522", "绿"), ("520", "黄"), ("530", "银")):
        n = case["neighbors"].get(tid)
        if n and (view[0] + 4 < n["pos"][0] < view[1] - 4
                  and view[2] + 4 < n["pos"][1] < view[3] - 4):
            sprite(ax, col, n["pos"][0], n["pos"][1], n["yaw"], n["l"], n["w"], z=7)
    sprite(ax, "蓝", ex, ez, ts["yaw"], ts["l"], ts["w"], z=8)
    ax.axis("off")

    # ---- 图例栏
    lx = 34.9
    for k, m in enumerate(shown):
        yy = 28.6 + k * 2.55
        col = RANK_COLOR[k]
        axl = p.axes(lx, yy - 0.55, 2.6, 1.1)
        axl.plot([0, 1], [0.5, 0.5], color=col, lw=0.9 + 11 * m["prob"])
        axl.set(xlim=(0, 1), ylim=(0, 1))
        axl.axis("off")
        p.text(lx + 3.1, yy - 0.35, "模态 %d · 权重 %.3f" % (m["mode_id"], m["prob"]),
               9.6, weight="bold", color=col)
        p.text(lx + 3.1, yy + 0.75, "末端半宽 %.1f m" % m["hw"][-1], 8.6, color=GREY)

    p.wire((lx, 36.9), (lx + 13.2, 36.9), c="#c6ced2", lw=0.8)
    notes = [("线宽 ∝ 权重 · 分类头", HEAD_GREEN),
             ("色带 = q05–q95 · 分位数头", HEAD_BLUE),
             ("灰虚线：匀速基线", "#4c565b"),
             ("模态 = 基线 + 有界残差", "#4c565b")]
    for i, (t, c) in enumerate(notes):
        p.text(lx, 38.2 + i * 1.55, t, 8.8, color=c)

    # ---- 右下：两个头的实际数值输出
    p.text(51.9, 27.6, "两个输出头在本帧的输出", 10.6, color=HEAD_BLUE, weight="bold")

    bx, by, bw, bh = 51.9, 29.0, 21.8, 10.6
    p.rect(bx, by, bw, bh, "white", "#c3cbcf", 0.7)
    p.text(bx + 0.9, by + 1.15, "分类头 · 七类概率", 9.4, weight="bold", color=HEAD_GREEN)
    bax = p.axes(bx + 5.6, by + 2.3, bw - 7.4, bh - 3.4)
    ordered = sorted(case["modes"], key=lambda m: m["mode_id"])
    labels = ["模态 %d" % m["mode_id"] for m in ordered] + ["模态外"]
    vals = [m["prob"] for m in ordered] + [case["p_unknown"]]
    cols = ["#b7c0c4"] * len(ordered) + ["#3f6b53"]
    for k, m in enumerate(shown):
        cols[ordered.index(m)] = RANK_COLOR[k]
    yy = np.arange(len(vals))[::-1]
    bax.barh(yy, vals, height=0.62, color=cols, edgecolor="none")
    for y_, v_ in zip(yy, vals):
        bax.text(v_ + 0.008, y_, "%.3f" % v_, va="center", fontsize=6.8, color=BODY)
    xmax = max(0.36, float(np.ceil(float(np.max(vals)) * 10) / 10 + 0.06))
    bax.set(yticks=yy, yticklabels=labels, xlim=(0, xmax))
    bax.tick_params(labelsize=6.9, length=0, pad=1.5)
    for lab, m in zip(bax.get_yticklabels(), ordered):
        if m in shown:
            lab.set_color(RANK_COLOR[shown.index(m)])
            lab.set_fontweight("bold")
    bax.set_xticks(list(np.arange(0, xmax + 1e-9, 0.1)))
    for s in ("top", "right", "left"):
        bax.spines[s].set_visible(False)
    bax.spines["bottom"].set(color="#9aa4a8", lw=0.6)

    qx, qy, qw, qh = 75.2, 29.0, 23.6, 10.6
    p.rect(qx, qy, qw, qh, "white", "#c3cbcf", 0.7)
    p.text(qx + 0.9, qy + 1.15, "分位数头 · 区间半宽 (q05–q95) / m",
           9.4, weight="bold", color=HEAD_BLUE)
    qax = p.axes(qx + 3.6, qy + 2.6, qw - 5.4, qh - 4.0)
    tgrid = np.arange(1, 16) * 0.2
    ends = []
    for k, m in enumerate(shown):
        col = RANK_COLOR[k]
        qax.plot(tgrid, m["hw"], color=col, lw=1.5, solid_capstyle="round")
        ends.append([float(m["hw"][-1]), float(m["hw"][-1]), col])
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.40)
    for val, ypos, col in ends:
        qax.text(3.08, ypos, "%.1f" % val, fontsize=6.9, color=col,
                 va="center", fontweight="bold")
    qax.set(xlim=(0, 3.45), ylim=(0, 3.4))
    qax.set_xticks([0, 1, 2, 3])
    qax.set_yticks([0, 1, 2, 3])
    qax.tick_params(labelsize=6.9, length=2, pad=1.2)
    for s in ("top", "right"):
        qax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        qax.spines[s].set(color="#9aa4a8", lw=0.6)
    qax.set_xlabel("时域 / s", fontsize=7.0, labelpad=1.0)
    qax.set_ylabel("半宽 / m", fontsize=7.0, labelpad=2.6)

    p.text(51.9, 41.6, "输出尺寸：6 个模态 × 15 步 × 2 坐标，每个坐标 3 个位置分位数。",
           8.9)
    p.text(51.9, 43.3, "本帧模态外质量 %.3f。" % case["p_unknown"], 9.6,
           weight="bold", color=HEAD_GREEN)


def build(out: Path, case_path: Path | None = None):
    case = load_case(case_path or CASE)
    spec = REG.spec_for(case["dataset"])
    img, ext = BG.load(case["dataset"], case["recording"], spec.data_dir)
    if img is None:
        raise FileNotFoundError("底图缺失")
    p = Plate()
    draw_input(p, img, ext, case)
    draw_encoder(p)
    draw_decoder(p)
    draw_prediction(p, case, img, ext)
    out.parent.mkdir(parents=True, exist_ok=True)
    p.fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(p.fig)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "修订图件" / "结构与案例"
                                         / "QTP幻灯片图.png"))
    ap.add_argument("--case", default=None)
    a = ap.parse_args()
    build(Path(a.out), Path(a.case) if a.case else None)
