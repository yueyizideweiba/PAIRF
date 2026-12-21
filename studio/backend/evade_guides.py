# -*- coding: utf-8 -*-
"""候选引导线（spec §I16 / T37）：3–5 条候选路径按**累积风险 J** 排序。

规格怎么定义的
--------------
* 候选引导线 = 直行 / 左偏 / 右偏 / 减速（必要时加"全力制动"），共 3–5 条；
* 每条按**位置-时间对齐**的累积风险 J 着色（蓝→红）；
* **T37**：J 最小的那条，其方向必须与 `apply_evasion` 选出的机动方向一致。

为什么不是"扫描最优角度"
------------------------
扫描角回答的是"往哪个方向打"，但规避动作是**有限机动族**（制动 / 转向 / 组合），
直接在这一族里按 J 排序，才能与 `apply_evasion` 的决策同口径比较。
参考文献（DRIFT）的 θ 扫描是用来算等值线的，不是用来给驾驶员建议的。

J 的口径：`avoid_field.trajectory_risk`（Multimodal 那篇的位置-时间对齐），
不是"空间最大值"——后者会把"不同时刻经过同一点"误判成交互。
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_P = None


def _pz():
    global _P
    if _P is None:
        import phase_zones as _m
        _P = _m
    return _P


def candidate_specs(params: Optional[Dict[str, Any]] = None) -> List[Tuple[str, float, float]]:
    """(名称, 横移量 m, 纵向加速度 m/s²)；横移正 = 左。

    横移量取"一个车道宽"而不是更大：车道宽是**可执行**的边界，
    跨两条车道的建议在多数场景里既不可执行也不可解释。
    """
    p = dict(params or {})
    lane_w = float(p.get("lane_width_m", 3.5))
    a_c = float(p.get("a_comfort_mps2", 3.0))
    a_e = float(p.get("cap_brake_mps2", p.get("a_emergency_mps2", 8.0)))
    return [("straight", 0.0, 0.0),
            ("brake_comf", 0.0, -a_c),
            ("brake_hard", 0.0, -a_e),
            ("left", +lane_w, 0.0),
            ("right", -lane_w, 0.0)]


# 默认时域 **8 s**，不是 3~4 s。理由（实测出来的）：
#   head-on 场景里自车以 8 m/s² 刹停只需 1.5 s、停在 9 m 处，**在 5 s 窗口内看它完全安全**；
#   但对向车 6.75 s 后会撞到这个停止点。引导线的时域必须盖住"刹停之后"的碰撞，
#   否则会推荐"急刹"而实际避不开（这正是 T37 失败的根因）。
DEFAULT_HORIZON_S = 8.0


def candidate_paths(pa: np.ndarray, va: np.ndarray, dims_a: Sequence[float],
                    params: Optional[Dict[str, Any]], horizon_s: float = DEFAULT_HORIZON_S,
                    dt: float = 0.1) -> List[Dict[str, Any]]:
    """把 5 条候选展开成世界坐标折线 + 时间轴。"""
    m = np.asarray(pa, dtype=np.float64)
    v = np.asarray(va, dtype=np.float64)
    fwd = np.array([float(v[0]), float(v[2])], dtype=np.float64)
    n = float(np.linalg.norm(fwd))
    if n < 0.5:                      # 停住时用位姿朝向
        fwd = np.array([float(m[0, 2]), float(m[2, 2])], dtype=np.float64)
        n = float(np.linalg.norm(fwd))
    fwd = fwd / n if n > 1e-9 else np.array([0.0, 1.0])
    left = np.array([-fwd[1], fwd[0]], dtype=np.float64)
    step = max(1, int(round(horizon_s / dt)))
    t = np.arange(step + 1, dtype=np.float64) * dt
    v0 = float(n)
    out: List[Dict[str, Any]] = []
    for name, lat_m, a_long in candidate_specs(params):
        s = v0 * t + 0.5 * a_long * t ** 2
        # 刹停后**停在停止点**，而不是退回起点：
        # 直接 np.maximum(s,0) 会让减速度大的候选在 t>t_stop 后"倒着开回原点"，
        # 于是 J 和接触判据都会严重低估它的风险（实测 brake_hard 因此被误判为最安全）。
        s = np.maximum.accumulate(np.maximum(s, 0.0))
        # 横移用 smoothstep 在 T_shift 内完成（与 F3(b) 的 smoothstep 剖面同口径）
        t_shift = max(0.5, 0.6 * horizon_s)
        u = np.clip(t / t_shift, 0.0, 1.0)
        w = u * u * (3.0 - 2.0 * u)
        lat = lat_m * w
        xy = np.stack([float(m[0, 3]) + fwd[0] * s + left[0] * lat,
                       float(m[2, 3]) + fwd[1] * s + left[1] * lat], axis=1)
        out.append({"name": name, "lat_m": float(lat_m), "a_long": float(a_long),
                    "xy": xy, "t": t})
    return out


def build_risk_frames(agents: Sequence[Dict[str, Any]], grid: Dict[str, Any],
                      params: Optional[Dict[str, Any]], horizon_s: float = DEFAULT_HORIZON_S,
                      dt: float = 0.2) -> List[Dict[str, Any]]:
    """沿时间轴生成风险场（匀速外推参与者 + 源项 + ADR 一步）。

    `agents` 每项 {center:[x,z], vel:[vx,vz], weight}。只做一步 ADR：
    这里要的是"风险在空间上大概落在哪"，不是完整的场演化（那是 F7 的事）。
    """
    import avoid_field as AF
    p = dict(params or {})
    n = max(1, int(round(horizon_s / dt)))
    frames = []
    for k in range(n + 1):
        tk = k * dt
        moved = []
        for a in agents:
            c = np.asarray(a.get("center") or [0.0, 0.0], dtype=np.float64)
            vv = np.asarray(a.get("vel") or [0.0, 0.0], dtype=np.float64)
            moved.append({"center": [float(c[0] + vv[0] * tk), float(c[1] + vv[1] * tk)],
                          "vel": [float(vv[0]), float(vv[1])],
                          "weight": float(a.get("weight", 1.0))})
        src = np.asarray(AF.source_field(moved, grid, p), dtype=np.float64)
        risk = AF.propagate_adr(src, src, [0.0, 0.0], 0.1, grid, p)
        frames.append({"t": float(tk), "grid": grid, "field": risk})
    return frames


def contact_flags(paths: Sequence[Dict[str, Any]], agents: Sequence[Dict[str, Any]],
                  params: Optional[Dict[str, Any]]) -> List[bool]:
    """每条候选路径是否会与（匀速外推的）参与者接触——**可行性前置**。

    为什么必须有这一步：J 是"风险暴露的积分"，它天然偏向"更慢"的机动
    （减速让你更久地待在远处），所以单看 J 几乎总是推荐急刹，
    连"必须打方向才能让开"的 head-on 也一样。T37 要的是"最安全的方向"，
    而安全的定义首先是**不撞**，其次才是暴露小。

    接触判据用圆近似（半径 = 两车半宽和 + 余量）：这里只做**筛选**，
    不做精确定量——精确的 OBB 接触在 `phase_zones` 里，别在两处各写一套。
    """
    p = dict(params or {})
    margin = float(p.get("guide_contact_margin_m", 0.6))
    ea = float(p.get("guide_ego_half_width_m", 1.0))
    flags: List[bool] = []
    for path in paths:
        xy = np.asarray(path["xy"], dtype=np.float64)
        t = np.asarray(path["t"], dtype=np.float64)
        hit = False
        for a in agents:
            c = np.asarray(a.get("center") or [0.0, 0.0], dtype=np.float64)
            vv = np.asarray(a.get("vel") or [0.0, 0.0], dtype=np.float64)
            hw = float(a.get("half_width_m", 1.1))
            for k in range(len(t)):
                oc = c + vv * t[k]
                if float(np.hypot(xy[k, 0] - oc[0], xy[k, 1] - oc[1])) < ea + hw + margin:
                    hit = True
                    break
            if hit:
                break
        flags.append(hit)
    return flags


def score_guides(paths: Sequence[Dict[str, Any]], risk_frames: Sequence[Dict[str, Any]],
                 params: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """每条候选路径算 J（位置-时间对齐的累积风险），按 J 升序返回。"""
    import avoid_field as AF
    out = []
    for p in paths:
        try:
            r = AF.trajectory_risk(risk_frames, p["xy"], p["t"], params)
            J = float(r.get("integral", r.get("mean", 0.0)))
        except Exception:  # noqa: BLE001
            J = float("inf")
        out.append({"name": p["name"], "lat_m": p["lat_m"], "a_long": p["a_long"],
                    "J": round(J, 6), "xy": p["xy"].tolist(), "t": p["t"].tolist()})
    out.sort(key=lambda d: d["J"])
    return out


def best_guide(pa: np.ndarray, va: np.ndarray, dims_a: Sequence[float],
               agents: Sequence[Dict[str, Any]], params: Optional[Dict[str, Any]],
               grid: Optional[Dict[str, Any]] = None, horizon_s: float = DEFAULT_HORIZON_S
               ) -> Dict[str, Any]:
    """一步到位：候选路径 → 风险场 → J 排序。"""
    import avoid_field as AF
    p = dict(params or {})
    g = grid if grid is not None else AF.default_grid(p)
    paths = candidate_paths(pa, va, dims_a, p, horizon_s=horizon_s)
    frames = build_risk_frames(agents, g, p, horizon_s=horizon_s)
    ranked = score_guides(paths, frames, p)
    hits = contact_flags(paths, agents, p)
    hit_of = {pt["name"]: h for pt, h in zip(paths, hits)}
    for d in ranked:
        d["contacts"] = bool(hit_of.get(d["name"], False))
    # **可行性前置**：不接触的候选优先，同等可行性下才比 J
    ranked.sort(key=lambda d: (bool(d["contacts"]), float(d["J"])))
    all_contact = all(d["contacts"] for d in ranked)
    return {"best": ranked[0] if ranked else None, "ranked": ranked,
            "horizon_s": float(horizon_s), "n_candidates": len(ranked),
            "all_candidates_contact": bool(all_contact)}


def guides_for_scene(tm, actor: int, others: Sequence[int], frame: int,
                     params: Optional[Dict[str, Any]] = None,
                     horizon_s: float = DEFAULT_HORIZON_S, max_others: int = 12
                     ) -> Dict[str, Any]:
    """给 API 用：从场景里取当前帧的参与者，算候选引导线（返回 J 排序 + 折线）。"""
    import phase_zones as P
    p = dict(params or {})
    frames = list(range(0, min(int(tm.num_frames), int(frame) + 1)))
    pa = tm.get_track_pose(int(actor), int(frame))
    if pa is None:
        return {"ok": False, "reason": "主车在该帧不可见"}
    pa = np.asarray(pa, dtype=np.float64)
    va = P._motion_series(tm, int(actor), frames, tm.fps)[1].get(int(frame), np.zeros(3))
    ags = []
    for o in list(others)[:max_others]:
        po = tm.get_track_pose(int(o), int(frame))
        if po is None:
            continue
        po = np.asarray(po, dtype=np.float64)
        vo = P._motion_series(tm, int(o), frames, tm.fps)[1].get(int(frame), np.zeros(3))
        dims_o = tm.get_track_dimensions(int(o))
        ags.append({"center": [float(po[0, 3]), float(po[2, 3])],
                    "vel": [float(vo[0]), float(vo[2])], "weight": 1.0,
                    "half_width_m": 0.5 * float(dims_o[0] if dims_o else 2.0)})
    r = best_guide(pa, va, tm.get_track_dimensions(int(actor)), ags, p, horizon_s=horizon_s)
    r["ok"] = True
    r["frame"] = int(frame)
    r["ego"] = [float(pa[0, 3]), float(pa[2, 3])]
    return r
