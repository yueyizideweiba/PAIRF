#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""复合冲突标签：最小车道内面间距 + 所需减速度（DRAC）。

只用"未来 3 s 内面间距 < 1 m"作标签，只认得"差点撞上"，认不出
"必须以大于 3 m/s^2 的减速度才能避免"这类冲突：高速跟驰时前车一旦
减速，ego 在 1 m 的面间距出现之前就已经进入必须急刹的状态，而这类
帧在间距标签下全部记成"安全"，任何提出预警的方法都会因此被记成误报。

这里用两个**互补的替代安全指标**（surrogate safety measures）共同定义
冲突，二者都由真值轨迹计算，与任何预测器无关：

    gap(t)  = 横向包围盒重叠时的纵向面间距（同 labels_lane_aware）
    v_rel   = 面间距的收缩速度
    DRAC(t) = v_rel^2 / (2 * max(gap, 0.1))      [m/s^2]

    hazard  = min_t gap(t) < gap_thr  或  max_t DRAC(t) > drac_thr

DRAC（deceleration rate to avoid a crash）是交通冲突分析里的标准指标，
含义是"按当前接近速度，为避免碰撞所需的最小减速度"。取两指标之一成立
即判冲突，对应"位置上危险"或"动力学上必须急刹"两种不同的风险形态。

产物：runs/kg_cases/labels_compound.json
      {dataset: {case_key: {frame: {"gap": g, "drac": d, "haz": 0/1}}}}
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402

LANE_LAT_MARGIN_M = 0.30
DRAC_CAP = 20.0
DATASET = ""          # 当前处理的数据集，供 _oncoming 判断坐标系是否按方向分开


def _yaw(st):
    h = st.get("heading")
    if h is not None:
        try:
            h = float(h)
            if abs(h) > 6.5:          # inD/rounD/exiD 原始为度
                h = math.radians(h)
            return h
        except Exception:  # noqa: BLE001
            pass
    vx, vz = float(st.get("vx") or 0.0), float(st.get("vz") or 0.0)
    return math.atan2(vx, vz) if (abs(vx) + abs(vz)) > 1e-6 else 0.0


def _oncoming(ego_st, oth_st):
    """对向车道上的参与者不是 ego 的冲突对象。

    highD/exiD 的对向车道各自沿自己的行驶方向定义 x 轴，两套坐标互不连通：
    对向车在 ego 的坐标系里可能落在正前方，且相对速度接近两者之和（本数据
    里出现过 76 m/s），既会给出虚假的 DRAC，也会把中央隔离带另一侧的车算成
    "3 s 内必然相撞"。与边界通道的边语义一致，航向差超过 150° 的整对排除。

    该过滤只对 highD 生效：高快速路的对向车道由中央隔离带物理隔开，两车永
    不相交；交叉口（inD）与环岛（rounD）里航向差接近 180° 的左转车恰恰是
    真实的交叉冲突，不能排除。
    """
    if DATASET != "highD":
        return False
    he, ho = _yaw(ego_st), _yaw(oth_st)
    d = abs((he - ho + math.pi) % (2.0 * math.pi) - math.pi)
    return d > math.radians(150.0)


def _gap_at(ego_st, oth_st):
    """单步随动坐标面间距；横向不重叠或参与者在车后返回 inf。

    车后的参与者不计：ego 制动无法改变与它的间距，这不是 ego 可执行的
    避撞动作，与边界通道的判定口径一致。
    """
    if _oncoming(ego_st, oth_st):
        return float("inf")
    ex, ez = float(ego_st["x"]), float(ego_st["z"])
    ox, oz = float(oth_st["x"]), float(oth_st["z"])
    yaw = _yaw(ego_st)
    fx, fz = math.sin(yaw), math.cos(yaw)
    lon = (ox - ex) * fx + (oz - ez) * fz
    if lon < 0.0:
        return float("inf")
    lat = (ox - ex) * fz - (oz - ez) * fx
    we, wo = float(ego_st.get("width") or 1.8), float(oth_st.get("width") or 1.8)
    le, lo = float(ego_st.get("length") or 4.5), float(oth_st.get("length") or 4.5)
    if abs(lat) - 0.5 * (we + wo) > LANE_LAT_MARGIN_M:
        return float("inf")
    return max(0.0, abs(lon) - 0.5 * (le + lo))


DRAC_HEADING_MAX_DEG = 45.0


def _codirectional(ego_st, oth_st, max_deg=DRAC_HEADING_MAX_DEG):
    """两车航向是否接近同向（跟驰/汇入几何）。

    DRAC（避免碰撞所需减速度）是**跟驰类**替代安全指标：它把面间距的收缩速度
    当成"追尾接近速度"。交叉口里横穿的车在进入 ego 车道走廊的瞬间同样满足
    "在前方且横向重叠"，间距以十几 m/s 的速度收缩，DRAC 直接顶到上限 20 m/s²，
    但两车其实是**错时通过**、从不接近——用这种帧当真值，会把一大批正常的交叉
    通行标成"风险"，任何方法都只能在噪声上比高低（实测 inD 上本方法 AUC 被压到
    0.45，低于随机）。因此 DRAC 只在同向对上计算，横穿对只保留面间距判据。
    """
    he, ho = _yaw(ego_st), _yaw(oth_st)
    d = abs((he - ho + math.pi) % (2.0 * math.pi) - math.pi)
    return d <= math.radians(max_deg)


def _pair_series(tracks, ego, pid, f, fut, step, fps):
    """一个参与者在未来窗口内的（原始帧号, 面间距, 是否同向）序列。"""
    seq = []
    tr = tracks[pid]
    for k in range(0, fut + 1, step):
        o = tr.get(f + k)
        e = tracks[ego].get(f + k)
        if o is None or e is None:
            continue
        seq.append((f + k, _gap_at(e, o), _codirectional(e, o)))
    return seq


def pair_metrics(tracks, ego, pid, f, fut, step, fps):
    """返回 (min_gap, max_drac)。只在有限间距上计算 DRAC。"""
    seq = _pair_series(tracks, ego, pid, f, fut, step, fps)
    best_g, best_d = float("inf"), 0.0
    dt = step / float(fps)
    prev = None
    prev_f = None
    for fr, g, codir in seq:
        if math.isfinite(g) and g < best_g:
            best_g = g
        if not math.isfinite(g):
            prev = None
            continue
        # 只对真正相邻的采样点求收缩速度：轨迹在中间断帧时，两点的间距差
        # 并不对应 step 帧，按固定 dt 除会凭空放大出一个接近速度。
        if prev is not None and fr - prev_f == step and codir:
            v = max(0.0, (prev - g) / max(1e-9, dt))
            if v > 0.3:
                d = v * v / (2.0 * max(0.1, g))
                if d > best_d:
                    best_d = d
        prev, prev_f = g, fr
    return best_g, min(DRAC_CAP, best_d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "kg_cases",
                                                  "labels_compound.json"))
    ap.add_argument("--horizon-s", type=float, default=3.0)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--gap-thr", type=float, default=1.0)
    ap.add_argument("--drac-thr", type=float, default=3.0)
    ap.add_argument("--datasets", nargs="+",
                    default=["highD", "exiD", "inD", "rounD"])
    ap.add_argument("--pool", default="picked", choices=("picked", "all"),
                    help="picked=3 个配图案例；all=A 段几何预筛的全部候选（对比实验用）")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--cands-dir", default=None,
                    help="改用 scan_candidates.py 的纯几何候选池目录")
    ap.add_argument("--recordings", type=int, nargs="*", default=None,
                    help="只处理这些 recording。LevelX 的 CSV 解析在本沙箱里会因"
                         "内存压力静默截断（见 read_recording 的 recording_truncated "
                         "报错），**一个进程只读一个 recording** 是唯一可靠的做法。")
    a = ap.parse_args()
    global DATASET
    cfg = C.load_config()
    out = {}
    pct = {}
    for ds in a.datasets:
        DATASET = str(ds)
        ddir = REG.resolve_data_dir(ds, cfg)
        _p = (os.path.join(ROOT, a.cands_dir, "cands_%s.json" % ds) if a.cands_dir
              else os.path.join(ROOT, "runs", "paper", "cases_%s.json" % ds))
        case_doc = json.load(open(_p, encoding="utf-8"))
        out[ds] = {}
        rows = []
        pool = sorted(case_doc["all" if a.cands_dir else a.pool],
                      key=lambda c: -float(c.get("geo_score") or 0.0))[:a.limit]
        if a.recordings is not None:
            keep = set(a.recordings)
            pool = [c for c in pool if int(c["recording"]) in keep]
        for c in pool:
            rid, ego = int(c["recording"]), int(c["ego"])
            try:
                rec = LA.read_recording(ds, ddir, rid)
            except Exception as exc:  # noqa: BLE001
                print("  跳过 %s r%d ego %d：读取失败 %r" % (ds, rid, ego, exc))
                continue
            tracks = rec["tracks"]
            fps = float(rec.get("fps") or 25.0)
            fut = int(round(a.horizon_s * fps))
            key = "r%d_%s" % (rid, ego)
            # 与消融/配对实验完全同一组帧：案例窗口 start 起、步长 2、共 125 帧
            start, nfr = int(c["start"]), int(c.get("frames", 250))
            frames = [f for f in range(start, start + nfr, 2) if f in tracks.get(ego, {})]
            if not frames:
                continue
            lab = {}
            for f in frames:
                g_min, d_max = float("inf"), 0.0
                for pid, tr in tracks.items():
                    if int(pid) == ego or f not in tr:
                        continue
                    g, d = pair_metrics(tracks, ego, int(pid), f, fut, a.step, fps)
                    if g < g_min:
                        g_min = g
                    if d > d_max:
                        d_max = d
                gap_v = None if not math.isfinite(g_min) else round(g_min, 3)
                haz = int((gap_v is not None and gap_v < a.gap_thr)
                          or d_max > a.drac_thr)
                lab[f] = {"gap": gap_v, "drac": round(d_max, 3), "haz": haz}
                rows.append((gap_v, d_max, haz))
            out[ds][key] = lab
            ng = sum(1 for _, _, h in rows[-len(lab):] if h)
            print("%-6s %-10s frames %3d  haz %3d  (gap<thr %3d, drac>thr %3d)"
                  % (ds, key, len(lab), ng,
                     sum(1 for g, _, _ in rows if g is not None and g < a.gap_thr),
                     sum(1 for _, d, _ in rows if d > a.drac_thr)))
        out[ds]["_summary"] = None
        ds_rows = [r for k, v in out[ds].items() if k != "_summary"
                   for r in v.values()]
        out[ds].pop("_summary")
        dracs = sorted(r["drac"] for r in ds_rows)
        gaps = sorted(r["gap"] for r in ds_rows if r["gap"] is not None)
        def q(arr, p):
            return None if not arr else round(arr[min(len(arr) - 1,
                                                     int(p * len(arr)))], 3)
        pct[ds] = {"n": len(ds_rows),
                   "drac_p50": q(dracs, 0.50), "drac_p90": q(dracs, 0.90),
                   "drac_p95": q(dracs, 0.95), "drac_max": q(dracs, 1.0),
                   "gap_p05": q(gaps, 0.05), "gap_p50": q(gaps, 0.50)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print()
    print("DRAC 分布（m/s^2）与面间距分位（m）:")
    for ds, s in pct.items():
        print("  %-6s n=%4d  drac p50=%6s p90=%6s p95=%6s max=%6s | gap p05=%6s p50=%6s"
              % (ds, s["n"], s["drac_p50"], s["drac_p90"], s["drac_p95"],
                 s["drac_max"], s["gap_p05"], s["gap_p50"]))
    print("→", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
