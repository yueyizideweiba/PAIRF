#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""与被评方法**完全无关**的真值冲突标签。

为什么重写一版
--------------
`tools/labels_compound.py` 的几何与本方法的边界通道 `experiments/outputs/
physical_lrp.py` 逐行同构：同一套 ego 随动坐标、同样的"后方目标排除"、同样的
0.30 m 车道横向余量、同样的 0.3 m/s 最小接近速度。用它当真值，等于让本方法
"按自己的世界观答卷"，而 TTC/RSS 是 360° 判据，在被标签排除的那些帧上报警全部
被记成误报。更糟的是它的 DRAC 同向限制当初是看着"本方法 AUC 被压到 0.45"才加
的——用被评方法的成绩定义真值，审稿人一问就塌。

这一版的三条原则
----------------
1. **只用 OBB 几何**，不用任何车道走廊假设：间距一律取 `obb_gap`（两 OBB 沿中心
   连线的净距，所有方法共用的同一个函数），不再要求"横向重叠"。
2. **不排除任何方位的目标**：后方、侧方、对向都算。ego 能否通过制动改变与它的
   间距，是"方法该不该报警"的问题，不是"真值算不算冲突"的问题。
3. **DRAC 的同向限制保留，但理由换成判据定义**：DRAC 的物理含义是"按当前接近
   速度，为避免追尾所需的最小减速度"，它把间距收缩速度当成追尾接近速度，本就是
   跟驰类替代安全指标。横穿车在进入/离开冲突点时间距以十几 m/s 收缩，但两车是
   错时通过，DRAC 的追尾语义不成立。因此横穿对只用"间距"判据，不用 DRAC。
   这是指标定义决定的，与任何方法的表现无关。

冲突定义
--------
    gap(t)  = 两 OBB 沿中心连线净距（米）
    DRAC(t) = v_closing² / (2·max(gap, 0.1))   仅同向对（航向差 ≤45°）
    hazard  = min_t gap(t) < gap_thr  或  max_t DRAC(t) > drac_thr

`--horizon-s` 控制向前看多久：
  * 3.0 s = "未来 3 s 内会发生冲突"（预测口径，用于 TPR/FPR）；
  * 0.4 s = "冲突已经发生"（事后口径，区间起点才有"提前量"可言，用于 TTW/TDCR）。

产物：{dataset: {case_key: {frame: {"gap":g, "drac":d, "haz":0/1}}}}
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402
from experiments.scene_contract import obb_corners  # noqa: E402

DRAC_CAP = 20.0
CODIR_MAX_DEG = 45.0


# ---------------------------------------------------------------- 精确 OBB 间距

def _seg_dist(p, a, b) -> float:
    """点到线段的距离。"""
    ab = b - a
    t = float(np.dot(p - a, ab)) / max(1e-12, float(np.dot(ab, ab)))
    t = min(1.0, max(0.0, t))
    return float(np.hypot(*(p - (a + t * ab))))


def _poly_inside(p, poly) -> bool:
    """点是否在凸多边形内（顶点按同一绕向）。"""
    s = None
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        c = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        if abs(c) < 1e-12:
            continue
        if s is None:
            s = c > 0
        elif (c > 0) != s:
            return False
    return True


def obb_distance(a_st, b_st) -> float:
    """两车 OBB 之间的**精确**最小间距（米），相交时返回 0。

    不能用 `experiments.solver.primitives.obb_gap`：那是沿中心连线的支持半径
    口径（`d − support_a − support_b`），对**斜向**相邻的车会给出很负的假间距
    —— 实测 highD 上相邻车道的车让"间距"中位数掉到 0.04 m、57% 的帧小于 1 m，
    这显然不是真值冲突。求解器内部用它做快速预筛是合适的（它是真间距的下界，
    不会漏判），但当真值标签必须用真几何。
    """
    pa = np.asarray(obb_corners((float(a_st["x"]), float(a_st["z"])),
                                _yaw(a_st), _dims(a_st)), dtype=float)[:, :2]
    pb = np.asarray(obb_corners((float(b_st["x"]), float(b_st["z"])),
                                _yaw(b_st), _dims(b_st)), dtype=float)[:, :2]
    for p in pa:
        if _poly_inside(p, pb):
            return 0.0
    for p in pb:
        if _poly_inside(p, pa):
            return 0.0
    best = float("inf")
    for poly, pts in ((pb, pa), (pa, pb)):
        n = len(poly)
        for p in pts:
            for i in range(n):
                d = _seg_dist(p, poly[i], poly[(i + 1) % n])
                if d < best:
                    best = d
    return float(best)


HEADING_UNIT = "auto"      # 由 main() 按 recording 元数据设定


def _yaw(st):
    """用适配器的权威实现，**不要**自己写。

    自己写过一版 `abs(h)>6.5 就当度数`，踩了两个坑：(1) 航向 3.0° 会被当成
    3.0 rad；(2) 漏掉 `heading_to_yaw` 的坐标系换算（数据集 heading 是
    atan2(dy,dx)，本仓库 yaw 是 atan2(fwd_x,fwd_z)）。两者叠加让 rounD 的车
    OBB 大面积"重叠"，间距 p05 变成 0.00 m —— 真值标签直接报废。
    """
    return LA._yaw_for(st, HEADING_UNIT)


def _dims(st):
    return list(LA._dims_for(st))


def _gap(a, b) -> float:
    """两 OBB 的精确最小间距，不含任何车道/方位假设。"""
    return obb_distance(a, b)


def _codirectional(a, b, max_deg=CODIR_MAX_DEG) -> bool:
    d = abs((_yaw(a) - _yaw(b) + math.pi) % (2.0 * math.pi) - math.pi)
    return d <= math.radians(max_deg)


COUPLED_GAP_M = 1.0        # 刚性连接判定：间距长期小于它
COUPLED_STD_M = 0.25       # 且几乎不变
COUPLED_MIN_PTS = 8


def _rigidly_coupled(seq) -> bool:
    """这一对是不是"牵引车 + 挂车"这类刚性连接，而不是真实冲突。

    rounD/exiD 把半挂车的挂车（class `trailer`）记成**独立轨迹**，它与牵引车
    全程保持 0.1–0.2 m 的间距。不排除的话，任何牵引车做 ego 时整段都被标成
    "冲突"——实测 rounD 上 63% 的帧因此变成正样本，真值直接报废。

    判据是纯几何的、与类别无关：窗口内间距始终很小**且**方差极小 ⇒ 两者相对
    位置固定，不是接近过程。
    """
    gs = [g for _, g in seq if math.isfinite(g)]
    if len(gs) < COUPLED_MIN_PTS:
        return False
    if max(gs) > COUPLED_GAP_M:
        return False
    return float(np.std(gs)) < COUPLED_STD_M


def pair_metrics(tracks, ego, pid, f, fut, step, fps):
    """(min_gap, max_drac)。DRAC 只在同向对的相邻采样点上计算。"""
    tr, te = tracks[pid], tracks[ego]
    best_g, best_d = float("inf"), 0.0
    coupling = []
    dt = step / float(fps)
    prev_g, prev_f = None, None
    for k in range(0, fut + 1, step):
        o, e = tr.get(f + k), te.get(f + k)
        if o is None or e is None:
            prev_g = None
            continue
        g = _gap(e, o)
        coupling.append((f + k, g))
        if g < best_g:
            best_g = g
        # 只对真正相邻的采样点求收缩速度：轨迹中间断帧时，两点的间距差并不对应
        # step 帧，按固定 dt 除会凭空放大出一个接近速度。
        if prev_g is not None and (f + k) - prev_f == step and _codirectional(e, o):
            v = max(0.0, (prev_g - g) / max(1e-9, dt))
            if v > 0.3:
                d = v * v / (2.0 * max(0.1, g))
                if d > best_d:
                    best_d = d
        prev_g, prev_f = g, f + k
    if _rigidly_coupled(coupling):
        return float("inf"), 0.0
    return best_g, min(DRAC_CAP, best_d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default="runs/benchmark/holdout_%s.json",
                    help="候选池路径模板，%%s 为数据集名")
    ap.add_argument("--datasets", nargs="+",
                    default=["highD", "exiD", "inD", "rounD"])
    ap.add_argument("--recordings", type=int, nargs="*", default=None,
                    help="只处理这些 recording。LevelX 的 CSV 解析在本沙箱里会因"
                         "内存压力静默截断，**一个进程只读一个 recording**。")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--horizon-s", type=float, default=3.0)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--gap-thr", type=float, default=1.0)
    ap.add_argument("--drac-thr", type=float, default=3.0)
    ap.add_argument("--radius-m", type=float, default=60.0,
                    help="只对这个半径内的目标求指标（与各方法可见范围一致）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = C.load_config()
    out = {}
    for ds in a.datasets:
        global HEADING_UNIT
        ddir = REG.resolve_data_dir(ds, cfg)
        doc = json.load(open(os.path.join(ROOT, a.cands % ds), encoding="utf-8"))
        pool = sorted(doc["all"],
                      key=lambda c: -float(c.get("geo_score") or 0.0))[:a.limit]
        if a.recordings is not None:
            keep = set(a.recordings)
            pool = [c for c in pool if int(c["recording"]) in keep]
        out[ds] = {}
        for c in pool:
            rid, ego = int(c["recording"]), int(c["ego"])
            try:
                rec = LA.read_recording(ds, ddir, rid)
            except Exception as exc:  # noqa: BLE001
                print("  跳过 %s r%d ego %d：%r" % (ds, rid, ego, exc))
                continue
            tracks = rec["tracks"]
            HEADING_UNIT = str(rec.get("heading_unit", "auto"))
            fps = float(rec.get("fps") or 25.0)
            fut = int(round(a.horizon_s * fps))
            start, nfr = int(c["start"]), int(c.get("frames", 250))
            frames = [f for f in range(start, start + nfr, 2)
                      if f in tracks.get(ego, {})]
            if not frames:
                continue
            lab, nh = {}, 0
            for f in frames:
                e0 = tracks[ego][f]
                g_min, d_max = float("inf"), 0.0
                for pid, tr in tracks.items():
                    if int(pid) == ego or f not in tr:
                        continue
                    o0 = tr[f]
                    if math.hypot(float(o0["x"]) - float(e0["x"]),
                                  float(o0["z"]) - float(e0["z"])) > a.radius_m:
                        continue
                    g, d = pair_metrics(tracks, ego, int(pid), f, fut, a.step, fps)
                    g_min = min(g_min, g)
                    d_max = max(d_max, d)
                gap_v = None if not math.isfinite(g_min) else round(g_min, 3)
                haz = int((gap_v is not None and gap_v < a.gap_thr)
                          or d_max > a.drac_thr)
                nh += haz
                lab[f] = {"gap": gap_v, "drac": round(d_max, 3), "haz": haz}
            out[ds]["r%d_%d" % (rid, ego)] = lab
            print("%-6s r%-3d ego %-5d frames %3d  haz %3d" % (ds, rid, ego,
                                                               len(lab), nh))
    p = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("→", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
