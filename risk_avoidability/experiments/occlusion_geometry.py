# -*- coding: utf-8 -*-
"""Rule-based geometric occlusion / ghost candidates.

Inputs are only online: ego pose, other participants' current OBBs and a
Lanelet2/OSM lane graph. For each drivable lane point in range, we test whether
the ego→point segment is blocked by another participant's OBB. A blocked
drivable cell becomes an `OcclusionSpec.geometry` candidate; no map/occluder
means no candidate (explicit missing, not fabricated).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .scene_contract import OcclusionSpec, obb_corners


def _inside(p: Tuple[float, float], poly: Sequence[Tuple[float, float]]) -> bool:
    x, z = p
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, zi = poly[i]
        xj, zj = poly[j]
        if ((zi > z) != (zj > z)) and (x < (xj - xi) * (z - zi) / (zj - zi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _blocked(ego, point, other_states, step_m: float = 1.5) -> Optional[int]:
    d = math.hypot(point[0] - ego[0], point[1] - ego[1])
    if d < 4.0:
        return None
    n = max(2, int(d / step_m))
    for k in range(1, n):
        a = k / n
        p = (ego[0] + a * (point[0] - ego[0]), ego[1] + a * (point[1] - ego[1]))
        for tid, st in other_states:
            poly = obb_corners(st.position, float(st.yaw), st.dimensions)
            if _inside(p, poly):
                return int(tid)
    return None


def blocked_duration_s(ctx, point: Tuple[float, float],
                       others_by_frame: Dict[int, List[Tuple[int, Any]]]) -> float:
    """该车道点被动态 OBB 连续遮挡了多少秒（只用当前帧及历史帧）。

    `t_occ` 是幽灵先验 `1-exp(-λ·t_occ)` 的输入：只用"当前这一帧被挡住"代入
    t_occ=0 会让先验恒为 0，幽灵永远没有质量。这里沿 `ctx.history_frames` 回溯，
    数连续被挡的帧数；第一次不被挡就停（遮挡是连续状态，不是累计计数）。
    """
    ego = int(ctx.ego_id)
    frames = [int(f) for f in sorted(getattr(ctx, "history_frames", ()))
              if int(f) <= int(ctx.frame)]
    fps = max(1e-6, float(getattr(ctx, "fps", 10.0) or 10.0))
    n = 0
    for f in reversed(frames):
        st = (ctx.tracks.get(ego) or {}).get(f)
        if st is None:
            break
        others = others_by_frame.get(f) or []
        if _blocked((float(st.position[0]), float(st.position[1])), point, others) is None:
            break
        n += 1
    return float(n) / fps



def infer_occlusion(ctx, max_range_m: float = 60.0, max_candidates: int = 8,
                    sample_every_m: float = 6.0) -> OcclusionSpec:
    """Build geometry ghosts on lane cells hidden by dynamic OBBs."""
    lanes = list(getattr(ctx.map, "lanes", []) or [])
    ego_st = (ctx.tracks.get(int(ctx.ego_id)) or {}).get(int(ctx.frame))
    if not lanes or ego_st is None:
        return OcclusionSpec(status="unavailable", source="geometry",
                             note="no_lane_geometry_or_ego")
    ego = (float(ego_st.position[0]), float(ego_st.position[1]))
    others = []
    for tid, tr in ctx.tracks.items():
        if int(tid) == int(ctx.ego_id):
            continue
        st = tr.get(int(ctx.frame))
        if st is not None:
            others.append((int(tid), st))
    cands: List[Dict[str, Any]] = []
    seen = set()
    # 每个历史帧的参与者快照：用于估计"该车道点已被连续挡住多久"。
    others_by_frame: Dict[int, List[Tuple[int, Any]]] = {}
    for f in sorted({int(x) for x in getattr(ctx, "history_frames", ())
                     if int(x) <= int(ctx.frame)}):
        lst = []
        for tid, tr in ctx.tracks.items():
            if int(tid) == int(ctx.ego_id):
                continue
            st = tr.get(int(f))
            if st is not None:
                lst.append((int(tid), st))
        others_by_frame[int(f)] = lst
    for lane in lanes:
        cl = lane.get("centerline") or []
        if len(cl) < 2:
            continue
        acc = 0.0
        for i in range(1, len(cl)):
            p0, p1 = cl[i - 1], cl[i]
            seg = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            acc += seg
            if acc < sample_every_m:
                continue
            acc = 0.0
            d = math.hypot(p1[0] - ego[0], p1[1] - ego[1])
            if d < 6.0 or d > float(max_range_m):
                continue
            occ = _blocked(ego, (float(p1[0]), float(p1[1])), others)
            if occ is None:
                continue
            bearing = math.degrees(math.atan2(p1[0] - ego[0], p1[1] - ego[1]))
            # π_lane：学习先验（ego future lane-following）优先；无模型则回退几何对齐
            lane_yaw = math.atan2(float(p1[1]) - float(p0[1]), float(p1[0]) - float(p0[0]))
            align = abs(math.cos(lane_yaw - float(ego_st.yaw)))
            lane_prior = round(0.5 + 0.5 * align, 3)
            # π_lane 幽灵先验：车道占用模型（AUC 0.974，标签为“未占用车道未来被进入”）。
            # 这不是“隐藏物体”监督标签；隐藏物体在 LevelX 没有标注，见文档说明。
            try:
                from . import lane_prior as LP
                occ_other = min((math.hypot(st.position[0] - p1[0],
                                            st.position[1] - p1[1])
                                 for _, st in others), default=60.0)
                clen = float(sum(math.hypot(cl[k][0] - cl[k - 1][0],
                                            cl[k][1] - cl[k - 1][1])
                                 for k in range(1, len(cl))))
                fv = LP.occupancy_feature_vector(
                    d, bearing, lane_yaw, float(ego_st.yaw),
                    float(lane.get("width_m") or 3.5),
                    math.hypot(*ego_st.velocity), len(others),
                    occ is not None, occ_other, clen)
                pr = LP.predict_occupancy(fv)
                if pr is not None:
                    # 与几何先验取保守 max：学习模型可提高先验，但不会把
                    # 几何上明确可行驶且被遮挡的车道压成 0。
                    lane_prior = round(max(float(lane_prior), min(0.99, float(pr))), 3)
            except Exception:  # noqa: BLE001
                pass
            key = (round(bearing / 8.0), round(d / 8.0))
            if key in seen:
                continue
            seen.add(key)
            t_occ = blocked_duration_s(ctx, (float(p1[0]), float(p1[1])),
                                       others_by_frame)
            cands.append({"source_id": "geo:lane:%s" % lane.get("lane_id"),
                          "occluder_id": int(occ),
                          "bearing_deg": round(float(bearing), 2),
                          "distance_m": round(float(d), 2),
                          "n_hypotheses": 1,
                          "class": "vehicle",
                          "lane_prior": lane_prior,
                          "class_prior": 0.5,
                          "t_occluded_s": round(float(t_occ), 4),
                          "first_visible_offset": 5,
                          "note": "rule-based: lane cell hidden by dynamic OBB"})
            if len(cands) >= int(max_candidates):
                break
        if len(cands) >= int(max_candidates):
            break
    return OcclusionSpec(status="explicit" if cands else "unavailable",
                         source="geometry_rule", geometry=cands,
                         note=("lane+dynamic OBB rule; %d candidates" % len(cands))
                         if cands else "no_blocked_drivable_lane_cell")
