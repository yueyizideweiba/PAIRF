"""Road/map constraints for generated accident trajectories.

This is a thin policy layer on top of ``road_rules.RoadModel``:

* every vehicle actor is checked against lane centerlines / lane heading;
* rear-end / stopped-lead: threat must share the ego's lane direction;
* cut-in: threat must start on a same-direction adjacent lane and end in ego lane;
* head-on: threat must be on an opposing lane and heading against ego;
* crossing / pedestrian: contact must be close to a junction / crosswalk anchor.

The module never mutates the TrackManager.  It returns a compact report that the
API surfaces as ``preview.road`` so the UI can show *why* a sample is accepted
or rejected.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import road_rules


def _center(actor, frame: int) -> Optional[np.ndarray]:
    poses = getattr(actor, "poses", None) or {}
    p = poses.get(int(frame))
    if p is None:
        return None
    p = np.asarray(p, dtype=np.float64)
    return p[:3, 3].copy()


def _heading(actor, frame: int) -> Optional[np.ndarray]:
    poses = getattr(actor, "poses", None) or {}
    p = poses.get(int(frame))
    if p is None:
        return None
    p = np.asarray(p, dtype=np.float64)
    h = p[:3, 2].copy()
    h[1] = 0.0
    n = float(np.linalg.norm(h))
    return h / n if n > 1e-9 else None


def _actor_report(rm, actor, frames: List[int]) -> Dict[str, Any]:
    centers = {}
    for f in frames:
        c = _center(actor, f)
        if c is not None:
            centers[int(f)] = c
    if len(centers) < 2:
        return {"n": 0, "on_road_ratio": 0.0, "lanes": [], "wrong_way": False,
                "lane": None, "lane_dir": None, "heading_err_med_deg": None}
    cls_name = str(getattr(actor, "class_name", "") or "")
    if cls_name == "pedestrian":
        # 行人横穿时运动方向垂直于车道，不能用车头方向过滤车道，否则会把
        # "正在过马路"判成离车道 30m。行人也只关心"是否在车行道附近"。
        ds, lanes = [], []
        for f in sorted(centers):
            lid, d = rm.lane_at(centers[f][[0, 2]], heading=None, max_d=1e9)
            ds.append(float(d)); lanes.append(lid)
        fs = sorted(centers)
        lane, dist = rm.lane_at(centers[fs[len(fs) // 2]][[0, 2]], heading=None, max_d=1e9)
        return {
            "n": len(ds), "on_road_ratio": float(np.mean(np.asarray(ds) <= road_rules.LANE_TOL_M)),
            "dist_med_m": float(np.median(ds)), "dist_max_m": float(np.max(ds)),
            "lanes": sorted({l for l in lanes if l is not None}),
            "wrong_way_frames": 0, "wrong_way": False,
            "lane": lane, "lane_dir": None, "heading_err_med_deg": None,
            "first_lane": lanes[0], "last_lane": lanes[-1],
            "first_center": [round(float(x), 3) for x in centers[fs[0]]],
            "last_center": [round(float(x), 3) for x in centers[fs[-1]]],
            "width_m": float(dist),
        }
    cls = rm.classify(centers, tol=road_rules.LANE_TOL_M)
    fs = sorted(centers)
    mid = fs[len(fs) // 2]
    h = _heading(actor, mid)
    lane, dist = rm.lane_at(centers[mid][[0, 2]], heading=h, max_d=12.0)
    ld = rm.lane_dir(lane, centers[mid][[0, 2]]) if lane is not None else None
    # first/last lane for cut-in semantics
    first_lane = rm.lane_at(centers[fs[0]][[0, 2]], heading=_heading(actor, fs[0]), max_d=12.0)[0]
    last_lane = rm.lane_at(centers[fs[-1]][[0, 2]], heading=_heading(actor, fs[-1]), max_d=12.0)[0]
    return {
        **cls,
        "lane": lane,
        "lane_dir": None if ld is None else [round(float(ld[0]), 4), round(float(ld[1]), 4)],
        "first_lane": first_lane,
        "last_lane": last_lane,
        "first_center": [round(float(x), 3) for x in centers[fs[0]]],
        "last_center": [round(float(x), 3) for x in centers[fs[-1]]],
        "width_m": float(dist),
    }


def _dot(a: Optional[List[float]], b: Optional[List[float]]) -> float:
    if not a or not b:
        return 0.0
    return float(a[0] * b[0] + a[1] * b[1])


def _nearest_anchor(rm, point, kinds=("crosswalk",), max_d: float = 60.0) -> Optional[Dict[str, Any]]:
    best = None
    p = np.asarray(point, dtype=np.float64).reshape(-1)[:3]
    for a in (rm.map.get("anchors") or []):
        if a.get("kind") not in kinds:
            continue
        q = np.asarray(a.get("at"), dtype=np.float64).reshape(-1)
        if q.size < 3:
            continue
        d = float(np.linalg.norm(q[[0, 2]] - p[[0, 2]]))
        if d > max_d:
            continue
        if best is None or d < best["dist_m"]:
            best = {"kind": a.get("kind"), "at": [round(float(x), 3) for x in q[:3]],
                    "dist_m": round(d, 2)}
    return best


def validate_sample(sample: Dict[str, Any], tm, renderer, scenario: str,
                    require_anchor: bool = True) -> Dict[str, Any]:
    """Return ``{"available", "pass", "reasons", "actors", "anchor"}``.

    Without a map the report is ``available=False, pass=True`` (backward compatible).
    """
    scene_path = getattr(renderer, "scene_path", None) if renderer is not None else None
    rm = road_rules.get_road_model(str(scene_path)) if scene_path else None
    if rm is None:
        return {"available": False, "pass": True, "reasons": [],
                "note": "scene has no usable HD map; map constraints skipped"}
    actors = sample.get("actors") or {}
    fps = float(sample.get("fps", 10.0) or 10.0)
    start = int(sample.get("start_frame", 0) or 0)
    n = int(sample.get("num_frames", 24) or 24)
    frames = list(range(start, start + n + 1))
    reports = {}
    for key, actor in actors.items():
        cls = getattr(actor, "class_name", None) or ""
        if cls not in ("vehicle", "pedestrian", "cyclist", "two_wheeler"):
            continue
        reports[str(key)] = _actor_report(rm, actor, frames)
    ego = reports.get("ego")
    threat_key = next((k for k in reports if k != "ego"), None)
    threat = reports.get(threat_key) if threat_key else None
    reasons: List[str] = []
    anchor = None

    if ego and threat:
        e_dir = ego.get("lane_dir")
        t_dir = threat.get("lane_dir")
        dot = _dot(e_dir, t_dir)
        if scenario in ("rear-end", "stopped-lead"):
            if ego.get("lane") and threat.get("lane") and ego["lane"] != threat["lane"] and dot < 0.55:
                reasons.append("前车与自车不在同一车道/同向车道")
            if threat.get("on_road_ratio", 0) < 0.55:
                reasons.append("前车轨迹偏离车道中心线")
            if threat.get("wrong_way"):
                reasons.append("前车航向与车道方向相反（逆行）")
        elif scenario == "cut-in":
            if threat.get("first_lane") and ego.get("lane") and threat["first_lane"] == ego["lane"]:
                reasons.append("加塞车起始就在自车车道，不是从相邻同向车道并入")
            if dot < 0.5:
                reasons.append("加塞车与自车不在同向车道（可能在对向车道）")
            if threat.get("wrong_way"):
                reasons.append("加塞车航向与车道方向相反（逆行）")
            if threat.get("on_road_ratio", 0) < 0.45:
                reasons.append("加塞车轨迹明显偏离车道")
        elif scenario == "head-on":
            if dot > -0.35:
                reasons.append("对向车不在对向车道（车道方向未与自车相反）")
            if threat.get("on_road_ratio", 0) < 0.45:
                reasons.append("对向车轨迹偏离车道")
        elif scenario in ("crossing",):
            hit = sample.get("collision_frame")
            cp = None
            if hit is not None:
                cp = _center(actors.get(threat_key), int(hit)) if threat_key else None
            if cp is None:
                cp = np.asarray(threat.get("last_center") or [0, 0, 0], dtype=np.float64)
            anchor = _nearest_anchor(rm, cp, kinds=("crosswalk", "stop_sign"), max_d=45.0)
            # junction_ahead along ego heading is a second acceptable anchor
            ja = None
            if ego:
                ego_c = np.asarray(ego.get("first_center") or [0, 0, 0], dtype=np.float64)
                eh = ego.get("lane_dir")
                h3 = np.array([eh[0], 0.0, eh[1]]) if eh else None
                ja = rm.junction_ahead(ego_c[[0, 2]], h3, max_dist=80.0)
            if anchor is None and ja is None:
                reasons.append("横穿事故碰撞点附近没有路口/斑马线锚点")
            elif anchor is None and ja is not None:
                anchor = {"kind": "junction", "at": ja.get("at"), "dist_m": ja.get("dist_m")}
        elif scenario in ("pedestrian-crossing", "occluded-pedestrian"):
            hit = sample.get("collision_frame")
            cp = None
            if hit is not None:
                cp = _center(actors.get(threat_key), int(hit)) if threat_key else None
            if cp is None:
                cp = np.asarray(threat.get("last_center") or [0, 0, 0], dtype=np.float64)
            # 放宽：斑马线 / 停车线 / 最近路口都可作为行人锚点，取最近者
            anchor = _nearest_anchor(rm, cp, kinds=("crosswalk", "stop_sign"), max_d=35.0)
            if ego:
                ego_c = np.asarray(ego.get("first_center") or [0, 0, 0], dtype=np.float64)
                eh = ego.get("lane_dir")
                h3 = np.array([eh[0], 0.0, eh[1]]) if eh else None
                ja = rm.junction_ahead(ego_c[[0, 2]], h3, max_dist=100.0)
                if ja is not None:
                    q = np.asarray(ja.get("at"), dtype=np.float64)
                    jd = float(np.linalg.norm(q[[0, 2]] - np.asarray(cp, dtype=np.float64)[[0, 2]]))
                    if jd <= 35.0 and (anchor is None or jd < float(anchor["dist_m"])):
                        anchor = {"kind": "junction", "at": [round(float(x), 3) for x in q[:3]],
                                  "dist_m": round(jd, 2)}
            if anchor is None:
                reasons.append("行人横穿碰撞点不在路口/停车线/斑马线附近")
            if threat.get("on_road_ratio", 0) < 0.20:
                reasons.append("行人轨迹没有经过车行道")

    # A threat that is fully off-road is a hard failure for every vehicle scenario.
    if threat and scenario not in ("pedestrian-crossing", "occluded-pedestrian"):
        if threat.get("on_road_ratio", 0) < 0.3:
            reasons.append("对方车辆大部分轨迹不在任何车道内")
    return {
        "available": True,
        "pass": len(reasons) == 0,
        "reasons": reasons,
        "scenario": scenario,
        "anchors": anchor,
        "ego": ego,
        "threat_key": threat_key,
        "threat": threat,
        "actors": reports,
        "lane_tolerance_m": road_rules.LANE_TOL_M,
    }
