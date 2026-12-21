# -*- coding: utf-8 -*-
"""Physical LRP (Last executable bRaKing Point) from predicted trajectories.

No future replay, no learned threshold, no phase proxy. For each ego/other mode
pair and each predicted step:

    d_LRP(t) = v_rel(t) * t_delay + v_rel(t)^2 / (2 * a_max)
    crossing iff  surface_gap(t) <= d_LRP(t)

The output is a probability over the K x K mode pairs plus the earliest
physical crossing time. This module is online: it consumes only PredictionBatch.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

LRP_PHYSICS_VERSION = "lrp-physics/1.1.0"

# 车道感知版本：只有当两个包围盒在**横向**上重叠时，"面间距"才有意义。
# 各向同性中心距减半长会把邻道超车也算成越界（横向 3.5 m、纵向 5 m 时
# 中心距 6.1 m，减去两个半长 4.5 m 只剩 1.6 m，10 m/s 的接近速度就足以
# 让 d_LRP 覆盖它）。这不物理：并排行驶的两车横向永远不相交。
LANE_LAT_MARGIN_M = 0.30


def _half_len(ctx, tid: int) -> float:
    st = (ctx.tracks.get(int(tid)) or {}).get(int(ctx.frame))
    try:
        return 0.5 * float(st.dimensions[2])
    except Exception:  # noqa: BLE001
        return 2.25


def _half_w(ctx, tid: int) -> float:
    st = (ctx.tracks.get(int(tid)) or {}).get(int(ctx.frame))
    try:
        return 0.5 * float(st.dimensions[0])
    except Exception:  # noqa: BLE001
        return 0.9


def _closing_speed(xy: Sequence[Sequence[float]], t: int, dt: float) -> float:
    if t <= 0:
        return 0.0
    p0, p1 = xy[t - 1], xy[t]
    return math.hypot(float(p1[0]) - float(p0[0]),
                      float(p1[1]) - float(p0[1])) / max(1e-9, float(dt))


def _lane_gap_series(me, mo, we: float, wo: float, le: float, lo: float,
                     margin: float = LANE_LAT_MARGIN_M):
    """在 ego 的随动坐标系里算每一步的"可达面间距"。

    返回 (gaps, lat_ok, ahead)：gaps[t] 为纵向面间距（横向不重叠时记 inf），
    lat_ok[t] 表示该步横向是否重叠，ahead[t] 表示参与者是否在 ego 航向前方
    （lon>=0）。ego 的航向由相邻预测点位移估计，转弯/环岛场景同样适用；
    位移过小时沿用上一帧航向。

    `ahead` 存在的原因：制动边界回答的是"ego 现在全力制动是否还能避开"，
    这个问题只对 ego 前方的参与者有意义——车尾有车逼近时，ego 制动不但
    不能避开，反而会缩短间距，物理上不该被计入"ego 可执行的制动边界"。
    不加这条过滤，排队场景（环岛、拥堵跟驰）里车后方的参与者会被算成
    越界，这是边界通道误报的主要来源之一。
    """
    n = min(len(me.xy), len(mo.xy))
    gaps: List[float] = []
    lat_ok: List[bool] = []
    ahead: List[bool] = []
    fx, fz = 1.0, 0.0
    for t in range(n):
        ex, ez = float(me.xy[t][0]), float(me.xy[t][1])
        if t + 1 < n:
            dx, dz = float(me.xy[t + 1][0]) - ex, float(me.xy[t + 1][1]) - ez
        elif t > 0:
            dx, dz = ex - float(me.xy[t - 1][0]), ez - float(me.xy[t - 1][1])
        else:
            dx = dz = 0.0
        nn = math.hypot(dx, dz)
        if nn > 1e-6:
            fx, fz = dx / nn, dz / nn
        ox, oz = float(mo.xy[t][0]), float(mo.xy[t][1])
        lon = (ox - ex) * fx + (oz - ez) * fz
        lat = (ox - ex) * (fz) - (oz - ez) * (fx)
        ahead.append(bool(lon >= 0.0))
        lat_clear = abs(lat) - 0.5 * (we + wo)
        if lat_clear > margin:
            gaps.append(float("inf"))
            lat_ok.append(False)
            continue
        gaps.append(max(0.0, abs(lon) - 0.5 * (le + lo)))
        lat_ok.append(True)
    return gaps, lat_ok, ahead


def _weighted_quantile(events, q: float) -> Optional[float]:
    """按 mode-pair 概率加权的越界时刻分位数（秒）。"""
    ev = sorted([(float(t), float(w)) for t, w in events if w > 0])
    total = sum(w for _, w in ev)
    if total <= 0:
        return None
    acc = 0.0
    for t, w in ev:
        acc += w
        if acc >= float(q) * total - 1e-12:
            return round(t, 3)
    return round(ev[-1][0], 3)


def crossing_time_distribution(events) -> Dict[str, Any]:
    """越界时刻的加权分布：p10/p50/p90 + 归一化直方（可画"LRP 分布窗口"）。"""
    ev = [(float(t), float(w)) for t, w in events if w > 0]
    total = sum(w for _, w in ev)
    if not ev or total <= 0:
        return {"status": "no_crossing", "p10": None, "p50": None, "p90": None,
                "n_events": 0, "total_weight": 0.0}
    return {"status": "ok",
            "p10": _weighted_quantile(ev, 0.10),
            "p50": _weighted_quantile(ev, 0.50),
            "p90": _weighted_quantile(ev, 0.90),
            "n_events": len(ev), "total_weight": round(total, 6),
            "distribution": [{"t_s": round(t, 3), "w": round(w, 6)}
                             for t, w in sorted(ev)],
            "note": "按 ego×other 模态对概率加权的首次越界时刻分布"}


def edge_eligible(ctx, pid: int, margin: float = LANE_LAT_MARGIN_M) -> bool:
    """当前快照上，这条 ego–participant 边是否"可能构成制动冲突"。

    知识图谱的边携带 relation / lane_band：相邻车道同向行驶与同车道前车
    是两种不同的关系。制动边界回答"现在踩刹车是否还来得及"，它只对两类
    关系有意义——同车道（横向包围盒在当前帧就重叠）与交叉（航向差明显，
    交叉路口/汇入口），对邻道同向并行没有意义：ego 的制动不会让它撞上
    邻道里并行的车，除非对方已经开始切入，而那时横向包围盒已经重叠。
    对向（航向差接近 180°）同样排除：那需要的是对向车道语义，不是制动
    边界，且 60 m/s 的接近速度会让 d_LRP 膨胀到数百米、持续误报。
    """
    e = (ctx.tracks.get(int(ctx.ego_id)) or {}).get(int(ctx.frame))
    o = (ctx.tracks.get(int(pid)) or {}).get(int(ctx.frame))
    if e is None or o is None:
        return False
    ex, ez = float(e.position[0]), float(e.position[1])
    ox, oz = float(o.position[0]), float(o.position[1])
    ev = getattr(e, "velocity", None) or (0.0, 0.0)
    ov = getattr(o, "velocity", None) or (0.0, 0.0)
    vx, vz = float(ev[0]), float(ev[1])
    # 与本仓库约定一致：前向 = (sin yaw, cos yaw)，yaw = atan2(vx, vz)
    if math.hypot(vx, vz) < 1e-6:
        he = 0.0
    else:
        he = math.atan2(vx, vz)
    fx, fz = math.sin(he), math.cos(he)
    dx, dz = ox - ex, oz - ez
    lon = dx * fx + dz * fz
    lat = dx * fz - dz * fx
    we = float(getattr(e, "dimensions", (1.8, 0, 4.5))[0] or 1.8)
    wo = float(getattr(o, "dimensions", (1.8, 0, 4.5))[0] or 1.8)
    if lon < 0.0:
        return False
    if abs(lat) - 0.5 * (we + wo) <= margin:
        return True
    if abs(float(ov[0])) + abs(float(ov[1])) < 0.5:
        return False
    ho = math.atan2(float(ov[0]), float(ov[1]))
    d = abs((he - ho + math.pi) % (2.0 * math.pi) - math.pi)
    return math.radians(30.0) <= d <= math.radians(150.0)


def compute(ctx, predictions: Dict[int, Any], a_max: float = 6.0,
            t_delay: float = 0.3, dt: float = 0.2,
            min_closing_mps: float = 0.3,
            lane_aware: bool = False,
            ego_committed: bool = False,
            use_edge_semantics: bool = True) -> Dict[str, Any]:
    """物理越界概率。

    `lane_aware=False` 复现旧口径（各向同性面间距，可对照旧结果）；
    `lane_aware=True` 只在横向包围盒重叠时统计越界，邻道并排/超车不再触发。
    两种口径的差异只体现在"面间距"的定义上，制动模型不变。

    `ego_committed=True` 时只沿 ego 的**最大概率轨迹**评估边界。理由：制动是
    纵向动作，改变不了 ego 的横向意图；把 ego 的变道模态也乘进来，等于一边问
    "踩刹车来不来得及"、一边假设 ego 会主动拐进别人车道，会把"如果我想变道
    就会撞"算成"现在刹不住"，在汇入/匝道场景里制造大量伪越界。
    """
    ego = int(ctx.ego_id)
    eb = predictions.get(ego)
    if eb is None or not getattr(eb, "modes", None):
        return {"schema_version": LRP_PHYSICS_VERSION, "status": "unavailable",
                "reason": "ego_prediction_missing", "lrp_probability": None}
    _ego_w = _half_w(ctx, ego)
    _ego_l = _half_len(ctx, ego)
    rows: List[Dict[str, Any]] = []
    all_events: List[tuple] = []      # (t_cross_s, mode-pair probability)
    for pid, pb in predictions.items():
        pid = int(pid)
        if pid == ego or not getattr(pb, "modes", None):
            continue
        if use_edge_semantics and not edge_eligible(ctx, pid):
            # 邻道并行/对向车不进入制动边界；这不是阈值问题，是关系语义
            # 问题（见 edge_eligible）。
            continue
        half = _half_len(ctx, ego) + _half_len(ctx, pid)
        per: List[Dict[str, Any]] = []
        cross_prob = 0.0
        _modes = eb.modes
        if ego_committed and _modes:
            _mi = max(range(len(_modes)), key=lambda k: float(_modes[k].prob))
            _modes = [_modes[_mi]]
        for i, me in enumerate(_modes):
            for j, mo in enumerate(pb.modes):
                if len(me.xy) != len(mo.xy):
                    continue
                # 仅沿 max-prob 轨迹评估时，ego 那一侧权重为 1（条件化在其
                # 自身最可能的未来上），其余模态对仍按两侧联合概率加权。
                w = float(mo.prob) if (ego_committed and len(_modes) == 1) else \
                    float(me.prob) * float(mo.prob)
                tc = None
                if lane_aware:
                    gaps, _lat, _ahead = _lane_gap_series(
                        me, mo, 2.0 * _ego_w, 2.0 * _half_w(ctx, pid),
                        2.0 * _ego_l, 2.0 * _half_len(ctx, pid))
                    prev_g = None
                    for t, gap in enumerate(gaps):
                        if not math.isfinite(gap) or not _ahead[t]:
                            # 车后方逼近：ego 制动改变不了这个间距，不计入
                            # 边界——否则排队跟驰场景会被系统性地误判越界。
                            prev_g = None
                            continue
                        v = (0.0 if prev_g is None else
                             max(0.0, (prev_g - gap) / max(1e-9, dt)))
                        # 预测中包围盒已经贴合：只有当确实还在相互接近、或 ego
                        # 本身仍在运动时才算越界。停车排队时相邻车距几厘米是
                        # 常态，此时"全力制动"已无可执行的空间，把它记成越界
                        # 只是把静止排队判成危险。
                        ego_v = (0.0 if t == 0 else
                                 math.hypot(float(me.xy[t][0]) - float(me.xy[t - 1][0]),
                                            float(me.xy[t][1]) - float(me.xy[t - 1][1]))
                                 / max(1e-9, float(dt)))
                        if gap <= 0.05:
                            if v >= min_closing_mps or ego_v >= 1.0:
                                tc = float(t + 1) * float(dt)
                                break
                            prev_g = gap
                            continue
                        prev_g = gap
                        if v < min_closing_mps:
                            continue
                        d_lrp = v * float(t_delay) + v * v / (2.0 * max(0.1, float(a_max)))
                        if gap <= d_lrp:
                            tc = float(t + 1) * float(dt)
                            break
                else:
                    prev_d = None
                    for t in range(len(me.xy)):
                        d = math.hypot(float(me.xy[t][0]) - float(mo.xy[t][0]),
                                       float(me.xy[t][1]) - float(mo.xy[t][1]))
                        gap = max(0.0, d - half)
                        v = (0.0 if prev_d is None else max(0.0, (prev_d - d) / max(1e-9, dt)))
                        prev_d = d
                        if v < min_closing_mps:
                            continue
                        d_lrp = v * float(t_delay) + v * v / (2.0 * max(0.1, float(a_max)))
                        if gap <= d_lrp:
                            tc = float(t + 1) * float(dt)
                            break
                if tc is not None:
                    cross_prob += w
                    per.append({"ego_mode": i, "other_mode": j, "t_cross_s": round(tc, 3),
                                "weight": round(w, 6)})
                    all_events.append((float(tc), float(w)))
        curve = None
        if per:
            first = min(per, key=lambda x: x["t_cross_s"])
            me, mo = _modes[first["ego_mode"]], pb.modes[first["other_mode"]]
            ts, ds, dl = [], [], []
            if lane_aware:
                _gaps, _, _ahead2 = _lane_gap_series(
                    me, mo, 2.0 * _ego_w, 2.0 * _half_w(ctx, pid),
                    2.0 * _ego_l, 2.0 * _half_len(ctx, pid))
                _prev = None
                for t, g in enumerate(_gaps):
                    if not math.isfinite(g) or not _ahead2[t]:
                        _prev = None
                        ts.append(round((t + 1) * float(dt), 3))
                        ds.append(None)
                        dl.append(None)
                        continue
                    v = (0.0 if _prev is None else
                         max(0.0, (_prev - g) / max(1e-9, dt)))
                    _prev = g
                    ts.append(round((t + 1) * float(dt), 3))
                    ds.append(round(g, 3))
                    dl.append(round(v * float(t_delay) + v * v / (2.0 * max(0.1, float(a_max))), 3))
            else:
                for t in range(len(me.xy)):
                    d0 = math.hypot(float(me.xy[t][0]) - float(mo.xy[t][0]),
                                    float(me.xy[t][1]) - float(mo.xy[t][1]))
                    gap = max(0.0, d0 - half)
                    v = (0.0 if t == 0 else max(0.0, (math.hypot(
                        float(me.xy[t - 1][0]) - float(mo.xy[t - 1][0]),
                        float(me.xy[t - 1][1]) - float(mo.xy[t - 1][1])) - d0) / max(1e-9, dt)))
                    ts.append(round((t + 1) * float(dt), 3))
                    ds.append(round(gap, 3))
                    dl.append(round(v * float(t_delay) + v * v / (2.0 * max(0.1, float(a_max))), 3))
            curve = {"pair": [ego, pid], "t": ts, "gap_m": ds, "d_lrp_m": dl,
                     "cross_s": first["t_cross_s"]}
        rows.append({"pair": [ego, pid], "crossed": bool(per),
                     "lrp_probability": round(float(cross_prob), 6),
                     "earliest_s": (min(x["t_cross_s"] for x in per) if per else None),
                     "crossings": per[:12], "curve": curve})
    if not rows:
        return {"schema_version": LRP_PHYSICS_VERSION, "status": "unavailable",
                "reason": "no_other_predictions", "lrp_probability": None}
    best = max(rows, key=lambda r: float(r["lrp_probability"]))
    crossed = [r for r in rows if r["crossed"]]
    return {"schema_version": LRP_PHYSICS_VERSION, "status": "ok",
            "method": "physical_braking_boundary",
            "a_max_mps2": float(a_max), "t_delay_s": float(t_delay),
            "lane_aware": bool(lane_aware),
            "lrp_probability": round(float(best["lrp_probability"]), 6),
            # 门槛式口径：只要存在**任一**越界模态对，边界就算被威胁。
            # 概率质量口径会随预测器把多少质量放在危险模态上漂移（旧结果里
            # 跨中央隔离带的对向车就能贡献 0.99），而"现在踩刹车是否已经来不及"
            # 本来就是一个存在性问题，不是频率问题。
            "lrp_any": 1.0 if crossed else 0.0,
            "earliest_s": (min(r["earliest_s"] for r in crossed) if crossed else None),
            "pairs": rows,
            "crossing_time": crossing_time_distribution(all_events),
            "note": ("d_LRP=v_rel*t_delay+v_rel^2/(2*a_max); crossing iff "
                     + ("lateral-overlap surface gap<=d_LRP" if lane_aware
                        else "isotropic surface gap<=d_LRP"))}
