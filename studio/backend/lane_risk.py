# -*- coding: utf-8 -*-
"""LCRD（Lane-Change Risk Differential）的正确实现：用 `LaneMap` 做**逐帧车道归属**。

定义（DRIFT）
-------------
    LCRD = κ(当前车道) − κ(目标车道)
> 0 表示"换到目标车道更安全"，即变道方向与风险梯度一致。

为什么之前那版不可用
--------------------
`tools/eval_lcrd.py` 的第一版没有车道归属，只能按"相对自车的左/右"分侧，
在弯道、多车道、以及自车自身横移时都会错（20 个用例只检出 1 次变道，两侧 κ 都是 1）。

本模块的做法
------------
1. **车道归属**：`LaneMap.nearest(pose)` 给出 `lane_id` 与横向偏移；
2. **目标车道**：把自车按当前速度外推 1.5 s，再查一次车道；若与当前车道不同，
   则目标车道 = 该车道（这是"车头已经指向哪条车道"的直接读法，比按左右分侧稳）；
3. **两侧风险**：把每个参与者按 `nearest` 归到车道，取各自车道上最严重的 κ；
   目标车道上没有参与者时 κ_target = 1.0（无风险）；
4. **LCRD = κ_current − κ_target**。

能力边界（必须写清）
--------------------
* 这是**几何+地图**的归属，不含信号灯/让行/可变车道语义；
* 外推 1.5 s 是基于当前速度的匀速假设，急转时会滞后；
* 无地图的场景返回 `None`，调用方跳过（不猜）。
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
        import phase_zones as _pz_mod
        _P = _pz_mod
    return _P


def _lanemap(tm, scene_path: Optional[str] = None):
    """取（并缓存经由 `lane_map` 模块）的车道图；不可用返回 None。"""
    try:
        import lane_map as LM
    except Exception:  # noqa: BLE001
        return None
    obj = getattr(tm, "lane_map_obj", None)
    if obj is not None:
        return obj
    path = scene_path or getattr(tm, "scene_path", None)
    if not path:
        return None
    try:
        return LM.get_lane_map(str(path))
    except Exception:  # noqa: BLE001
        return None


def lane_at(lm, pos: Sequence[float], max_dist: float = 8.0) -> Optional[Dict[str, Any]]:
    if lm is None:
        return None
    try:
        return lm.nearest(np.array([float(pos[0]), 0.0, float(pos[2])], dtype=np.float64),
                          max_dist=max_dist)
    except Exception:  # noqa: BLE001
        return None


def _predict(pos: np.ndarray, vel: np.ndarray, dt: float) -> np.ndarray:
    out = np.array(pos, dtype=np.float64, copy=True)
    out[0] += float(vel[0]) * dt
    out[2] += float(vel[2]) * dt
    return out


def lane_change_differential(tm, actor: int, others: Sequence[int], frames: Sequence[int],
                             fps: float, params: Dict[str, Any],
                             horizon_s: float = 1.5,
                             lane_map=None) -> Optional[Dict[str, Any]]:
    """在窗口内找**第一次变道**，返回该帧的 LCRD 与明细；没检出变道返回 None。"""
    P = _pz()
    lm = lane_map if lane_map is not None else _lanemap(tm)
    if lm is None:
        return None
    frames = [int(f) for f in frames]
    if not frames:
        return None
    mot = P._motion_series(tm, actor, frames, float(fps))
    dims_a = tm.get_track_dimensions(int(actor))
    zeros = np.zeros(3, dtype=np.float64)
    for f in frames:
        pa = tm.get_track_pose(int(actor), f)
        if pa is None:
            continue
        pa = np.asarray(pa, dtype=np.float64)
        va = mot[1].get(f, zeros)
        cur = lane_at(lm, pa[:3, 3])
        if cur is None:
            continue
        pred = _predict(pa[:3, 3], va, horizon_s)
        tgt = lane_at(lm, pred)
        if tgt is None or tgt["lane_id"] == cur["lane_id"]:
            continue
        # 检出变道：在**变道起始帧**比较两条车道的风险
        risks: Dict[str, float] = {}
        detail: List[Dict[str, Any]] = []
        for o in others:
            po = tm.get_track_pose(int(o), f)
            if po is None:
                continue
            po = np.asarray(po, dtype=np.float64)
            lo = lane_at(lm, po[:3, 3])
            if lo is None:
                continue
            vo = P._motion_series(tm, int(o), frames, float(fps))[1].get(f, zeros)
            try:
                rr = P.analyze_pair(pa, va, zeros, dims_a, po, vo, zeros,
                                    tm.get_track_dimensions(int(o)),
                                    P._class_of(tm.get_track_dimensions(int(o))),
                                    dict(params))
            except Exception:  # noqa: BLE001
                continue
            kap = float((rr.get("decision") or {}).get("kappa") or 1.0)
            lid = lo["lane_id"]
            risks[lid] = min(risks.get(lid, 1.0), kap)
            detail.append({"other": int(o), "lane": lid, "kappa": round(kap, 4)})
        k_cur = float(risks.get(cur["lane_id"], 1.0))
        k_tgt = float(risks.get(tgt["lane_id"], 1.0))
        # **符号**：κ 是"可避性"（越高越安全），而 LCRD 的定义用的是"风险"（越高越危险），
        # 所以 risk = 1 - κ，LCRD = risk_cur - risk_tgt = κ_tgt - κ_cur。
        return {"frame": int(f), "lane_current": cur["lane_id"], "lane_target": tgt["lane_id"],
                "lateral_m": round(float(cur.get("lateral_m") or 0.0), 3),
                "pred_lateral_m": round(float(tgt.get("lateral_m") or 0.0), 3),
                "kappa_current": round(k_cur, 4), "kappa_target": round(k_tgt, 4),
                "lcrd": round(k_tgt - k_cur, 4),      # >0：目标车道更安全（变道有理由）
                "risk_current": round(1.0 - k_cur, 4),
                "risk_target": round(1.0 - k_tgt, 4),
                "n_others_on_lanes": len(detail), "detail": detail}
    return None


def lane_attribution_coverage(tm, actor: int, frames: Sequence[int],
                              lane_map=None) -> Dict[str, Any]:
    """归属覆盖率（用于验收：地图能覆盖多少帧）。无地图时返回 {available: False}。"""
    lm = lane_map if lane_map is not None else _lanemap(tm)
    if lm is None:
        return {"available": False}
    hit = 0
    for f in frames:
        pa = tm.get_track_pose(int(actor), int(f))
        if pa is None:
            continue
        if lane_at(lm, np.asarray(pa, dtype=np.float64)[:3, 3]) is not None:
            hit += 1
    n = len([f for f in frames if tm.get_track_pose(int(actor), int(f)) is not None])
    return {"available": True, "frames": n, "attributed": hit,
            "coverage": (hit / n) if n else 0.0, "n_lanes": len(getattr(lm, "lanes", {}) or {})}
