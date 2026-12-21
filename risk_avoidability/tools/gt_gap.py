# -*- coding: utf-8 -*-
"""案例窗口的**真实**最小车身间距（矩形 SAT，不是中心距或支持半径近似）。

为什么要单独写：`paper_cases._pair_metrics` 的几何余量用于 A 段打分，`primitives.obb_gap`
用的是“沿中心连线的支持半径”口径，两者在“旁车是长挂车、并排通过”时都会给出严重
偏小甚至负的间距（实测 highD 908/907 给 -4.8 m，实际 0.79 m）。配图标题要写
“真实最小间距 X m、未发生碰撞”，必须用严格的矩形-矩形距离。
"""
from __future__ import annotations
import math
from typing import Dict, Iterable, Optional, Tuple
import numpy as np


def corners(x: float, z: float, yaw: float, length: float, width: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    fwd = np.array([s, c]); lat = np.array([c, -s])
    ctr = np.array([x, z])
    return np.array([ctr + a * length / 2 * fwd + a * b * width / 2 * lat
                     for a in (1, -1) for b in (1, -1)])


def _overlap(A: np.ndarray, B: np.ndarray) -> bool:
    for P, Q in ((A, B), (B, A)):
        for i in range(len(P)):
            e = P[(i + 1) % len(P)] - P[i]
            n = np.array([-e[1], e[0]])
            a, b = P @ n, Q @ n
            if a.max() < b.min() or b.max() < a.min():
                return False
    return True


def _seg_seg(p, q, r, s) -> float:
    def pt_seg(p, a, b):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
        return float(np.linalg.norm(p - (a + t * ab)))
    return min(pt_seg(p, r, s), pt_seg(q, r, s), pt_seg(r, p, q), pt_seg(s, p, q))


def rect_gap(A: np.ndarray, B: np.ndarray) -> float:
    """两矩形的最小车身间距；重叠返回 0。"""
    if _overlap(A, B):
        return 0.0
    return min(_seg_seg(A[i], A[(i + 1) % 4], B[j], B[(j + 1) % 4])
               for i in range(4) for j in range(4))


def yaw_of(raw: dict, fallback: float = 0.0) -> float:
    sp = math.hypot(raw["vx"], raw["vz"])
    if sp > 0.5:
        return math.atan2(raw["vx"], raw["vz"])
    if raw.get("heading") is not None:
        return math.radians(90.0 - float(raw["heading"]))
    return fallback


MIN_DIM_M = 0.5          # 长或宽小于此值视为退化标注（LevelX 里 0.0×0.0 的骑行者）
RIGID_STD_M = 0.35       # 相对中心距的标准差门限
RIGID_RANGE_M = 14.0     # 且平均中心距在此以内 → 判为刚性连接（牵引挂车）


def _degenerate(raw: dict) -> bool:
    return float(raw.get("length") or 0.0) < MIN_DIM_M or float(raw.get("width") or 0.0) < MIN_DIM_M


def _rigidly_coupled(tr_a: dict, tr_b: dict, f0: int, f1: int) -> bool:
    """牵引挂车在 LevelX 里是两个独立目标，彼此永远“重叠”，必须排除。

    判据：共现窗口内中心距几乎不变（std < RIGID_STD_M）且始终很近。真实的接近
    冲突一定伴随中心距的显著变化，不会被误杀。
    """
    d = [math.hypot(tr_a[f]["x"] - tr_b[f]["x"], tr_a[f]["z"] - tr_b[f]["z"])
         for f in range(int(f0), int(f1)) if f in tr_a and f in tr_b]
    if len(d) < 25:
        return False
    arr = np.asarray(d)
    return bool(arr.std() < RIGID_STD_M and arr.mean() < RIGID_RANGE_M)


def window_min_gap(rec: dict, ego: int, f0: int, f1: int,
                   participants: Optional[Iterable[int]] = None,
                   radius: float = 60.0) -> Tuple[float, Optional[int], Optional[int]]:
    """窗口 [f0, f1) 内 ego 与（指定或半径内全部）他车的真实最小间距。

    返回 (gap_m, other_id, frame)。只看车辆/行人等一切有 OBB 的目标。
    """
    tr = rec["tracks"].get(int(ego)) or {}
    pid = None if participants is None else {int(p) for p in participants}
    skip = {int(t) for t, otr in rec["tracks"].items()
            if int(t) != int(ego)
            and (_degenerate(next(iter(otr.values())))
                 or _rigidly_coupled(tr, otr, f0, f1))}
    best: Tuple[float, Optional[int], Optional[int]] = (1e9, None, None)
    # 先用“中心距 − 两车外接圆半径”做下界剪枝；只有下界比当前最优还小的对才做
    # 精确的矩形-矩形距离（纯 Python，很贵）。
    for f in range(int(f0), int(f1)):
        e = tr.get(f)
        if e is None:
            continue
        ey = yaw_of(e)
        re_ = 0.5 * math.hypot(e["length"], e["width"])
        A = None
        for tid, otr in rec["tracks"].items():
            if int(tid) == int(ego) or int(tid) in skip or (
                    pid is not None and int(tid) not in pid):
                continue
            o = otr.get(f)
            if o is None:
                continue
            d = math.hypot(o["x"] - e["x"], o["z"] - e["z"])
            if d > radius:
                continue
            lower = d - re_ - 0.5 * math.hypot(o["length"], o["width"])
            if lower >= best[0]:
                continue
            if A is None:
                A = corners(e["x"], e["z"], ey, e["length"], e["width"])
            g = rect_gap(A, corners(o["x"], o["z"], yaw_of(o, ey),
                                    o["length"], o["width"]))
            if g < best[0]:
                best = (g, int(tid), f)
                if g <= 0.0:
                    return best
    return best


def cv_ttc(rec: dict, ego: int, f0: int, f1: int, horizon_s: float = 5.0,
           step_s: float = 0.1, radius: float = 60.0
           ) -> Tuple[float, Optional[int], Optional[int]]:
    """窗口内的**最小矩形 TTC**：两车都按当前速度直行，车身何时真正重叠。

    为什么不用最小间距做"危险"判据：最小间距分不清"擦身而过"和"正面逼近"。
    实测 highD 908 / exiD 148 / rounD 32 这三个最小间距最小（0.07–0.79 m）的窗口，
    全是横向保持 ~3 m 的并行超越，小间距只因为对方是 17 m 长的挂车——求解器判它们
    可规避完全正确。CV 外推则天然排除并行：横向错开的两条平行轨迹永远不重叠，
    TTC = inf。

    返回 (ttc_s, other_id, frame)；无冲突返回 (inf, None, None)。
    """
    tr = rec["tracks"].get(int(ego)) or {}
    skip = {int(t) for t, otr in rec["tracks"].items()
            if int(t) != int(ego)
            and (_degenerate(next(iter(otr.values())))
                 or _rigidly_coupled(tr, otr, f0, f1))}
    steps = np.arange(0.0, float(horizon_s) + 1e-9, float(step_s))
    best: Tuple[float, Optional[int], Optional[int]] = (float("inf"), None, None)
    for f in range(int(f0), int(f1)):
        e = tr.get(f)
        if e is None:
            continue
        ey = yaw_of(e)
        for tid, otr in rec["tracks"].items():
            if int(tid) == int(ego) or int(tid) in skip:
                continue
            o = otr.get(f)
            if o is None or math.hypot(o["x"] - e["x"], o["z"] - e["z"]) > radius:
                continue
            oy = yaw_of(o, ey)
            for t in steps:
                if t >= best[0]:
                    break
                A = corners(e["x"] + e["vx"] * t, e["z"] + e["vz"] * t, ey,
                            e["length"], e["width"])
                B = corners(o["x"] + o["vx"] * t, o["z"] + o["vz"] * t, oy,
                            o["length"], o["width"])
                if _overlap(A, B):
                    best = (float(t), int(tid), f)
                    break
    return best


def gap_breakdown(rec: dict, ego: int, frame: int, other: int) -> Dict[str, float]:
    """把某一帧的两车间距分解成纵向/横向，并给出 SAT 净距。

    为什么必须分解：单个 SAT 最小间距会严重误导。实测 exiD 148 vs 146 在最接近帧
    SAT 只有 0.07 m，听起来是"7 厘米险撞"，分解后却是——纵向差 11.1 m（ego 在后方）、
    横向差 2.9 m（相邻车道）、**横向余量仅 0.27 m**；那 0.07 m 是"ego 前角 ↔ 17.6 m
    长挂车后角"的斜对角距离，且该挂车标注宽 3.4 m（超 2.55 m 法定上限，框含后视镜）
    并偏离本车道中心 0.78 m 压向 ego。即几何标注的产物，不是正面逼近。

    返回 {d_long, d_lat, lat_clearance, sat_gap}，均为米；d_long>0 表示对方在前方。
    """
    e = (rec["tracks"].get(int(ego)) or {}).get(int(frame))
    o = (rec["tracks"].get(int(other)) or {}).get(int(frame))
    if e is None or o is None:
        return {}
    ey = yaw_of(e)
    fwd = np.array([math.sin(ey), math.cos(ey)])
    lft = np.array([math.cos(ey), -math.sin(ey)])
    d = np.array([o["x"] - e["x"], o["z"] - e["z"]])
    d_long, d_lat = float(d @ fwd), float(d @ lft)
    return {
        "d_long": d_long, "d_lat": d_lat,
        "lat_clearance": abs(d_lat) - 0.5 * (e["width"] + o["width"]),
        "long_clearance": abs(d_long) - 0.5 * (e["length"] + o["length"]),
        "sat_gap": rect_gap(corners(e["x"], e["z"], ey, e["length"], e["width"]),
                            corners(o["x"], o["z"], yaw_of(o, ey),
                                    o["length"], o["width"])),
        "other_width": float(o["width"]), "other_length": float(o["length"]),
    }
