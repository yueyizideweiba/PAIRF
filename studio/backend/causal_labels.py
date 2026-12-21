"""B5: causal-chain annotation for generated accident trajectories.

Every sample gets a trigger label plus visibility start/end frames, so the
sample can answer *why* the accident happened, not only *that* it happened.

Taxonomy
--------
Primary triggers:
  ``lead_hard_brake``, ``cut_in``, ``oncoming_lane_encroachment``,
  ``crossing_encroachment``, ``occluded_crossing``, ``pedestrian_crossing``,
  ``rear_end_inattention``, ``ego_emergency_braking``, ``side_swipe``,
  ``signal_violation`` (only when a signal state is supplied),
  ``low_mu_braking`` (only when a surface mu is supplied).

Contributing factors are evidence-gated: ``speeding``, ``tailgating``,
``late_braking``, ``limited_visibility``, ``distraction``, ``wet_surface``,
``vulnerable_road_user``.

Visibility is measured in the ego camera:
  1. in-frustum test on the 8 bbox corners (depth > 0.5 m);
  2. dynamic occlusion test: the camera->target segment in BEV must not cross
     another actor's footprint that is closer to the camera.

Static occluders (buildings/vegetation) are **not** ray-cast here; the module
says so in the output instead of pretending the visibility is complete.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import light_scene as L


# ---------------------------------------------------------------------------
# camera projection / visibility
# ---------------------------------------------------------------------------


def project_point(cam: Dict[str, np.ndarray], p: Sequence[float]) -> Optional[Tuple[float, float, float]]:
    c2w = cam["c2w"]
    try:
        view = np.linalg.inv(c2w)
    except np.linalg.LinAlgError:
        return None
    pc = view @ np.array([float(p[0]), float(p[1]), float(p[2]), 1.0])
    if pc[2] <= 0.5:
        return None
    uv = cam["K"] @ pc[:3]
    return float(uv[0] / uv[2]), float(uv[1] / uv[2]), float(pc[2])


def project_bbox(cam: Dict[str, np.ndarray], pose: np.ndarray,
                 dims: Sequence[float]) -> Dict[str, Any]:
    w, h, l = [max(0.1, float(x)) for x in dims[:3]]
    corners = np.array([
        [-w / 2, -h / 2, -l / 2], [w / 2, -h / 2, -l / 2],
        [w / 2, h / 2, -l / 2], [-w / 2, h / 2, -l / 2],
        [-w / 2, -h / 2, l / 2], [w / 2, -h / 2, l / 2],
        [w / 2, h / 2, l / 2], [-w / 2, h / 2, l / 2],
    ], dtype=np.float64)
    world = (np.asarray(pose, np.float64)[:3, :3] @ corners.T).T + np.asarray(pose, np.float64)[:3, 3]
    W, H = float(cam["width"]), float(cam["height"])
    uvs = []
    inside = 0
    for p in world:
        pr = project_point(cam, p)
        if pr is None:
            continue
        u, v, z = pr
        uvs.append((u, v, z))
        if 0.0 <= u < W and 0.0 <= v < H:
            inside += 1
    center = project_point(cam, np.asarray(pose, np.float64)[:3, 3])
    center_inside = bool(center is not None and 0.0 <= center[0] < W and 0.0 <= center[1] < H)
    return {
        "visible": bool(inside >= 2 or center_inside),
        "corners_inside": int(inside),
        "center_inside": center_inside,
        "in_frustum_ratio": round(float(inside / 8.0), 3),
        "uv_bbox": None if not uvs else [
            round(float(min(u for u, _, _ in uvs)), 1), round(float(min(v for _, v, _ in uvs)), 1),
            round(float(max(u for u, _, _ in uvs)), 1), round(float(max(v for _, v, _ in uvs)), 1)],
    }


def _segments_intersect(p: np.ndarray, q: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    def cross(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    d1 = cross(p, q, a)
    d2 = cross(p, q, b)
    d3 = cross(a, b, p)
    d4 = cross(a, b, q)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    return False


def is_occluded(cam_origin: Sequence[float], target: np.ndarray, target_dims: Sequence[float],
                others: Iterable[Tuple[np.ndarray, Sequence[float]]]) -> bool:
    """Dynamic occlusion along the camera->target centre ray in BEV."""
    p = np.array([float(cam_origin[0]), float(cam_origin[2])], dtype=np.float64)
    q = np.array([float(target[0, 3]), float(target[2, 3])], dtype=np.float64)
    seg = q - p
    seg_len = float(np.linalg.norm(seg))
    if seg_len < 1.0:
        return False
    dirv = seg / seg_len
    for pose, dims in others:
        c = np.array([float(pose[0, 3]), float(pose[2, 3])], dtype=np.float64)
        proj = float(np.dot(c - p, dirv))
        if proj <= 0.5 or proj >= seg_len - 1.5:
            continue
        poly = L.obb_corners(pose, dims)
        # quick reject: distance from centre to ray must be smaller than bbox radius
        dv = c - p
        perp = abs(float(dirv[0] * dv[1] - dirv[1] * dv[0]))
        if perp > 0.5 * max(float(dims[0]), float(dims[2])) + 1.2:
            continue
        for i in range(4):
            if _segments_intersect(p, q, poly[i], poly[(i + 1) % 4]):
                return True
        # camera inside the other footprint (occluder covers the view)
        if L.obb_overlap(L.pose_from_xz_yaw(p[0], p[1], 0.0), [0.4, 0.4, 0.4], pose, dims)[0]:
            return True
    return False


class _TrackActor:
    """Minimal actor view over a live TrackManager (for Studio batch labels)."""

    def __init__(self, key: str, poses: Dict[int, np.ndarray], dims: Sequence[float],
                 class_name: str = "vehicle"):
        self.key = key
        self.poses = poses
        self.dims = list(dims)
        self.class_name = class_name


def labels_from_tm(tm, renderer, ego_tid: int, threat_tid: Optional[int],
                   other_tids: Sequence[int], frames: Sequence[int],
                   scenario: str, design: Optional[Dict[str, Any]] = None,
                   impact_frame: Optional[int] = None, fps: float = 10.0,
                   map_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """B5 labels for a case that was just written into a live TrackManager."""
    def _mk(tid: int, key: str):
        poses = {}
        for f in frames:
            p = tm.get_track_pose(int(tid), int(f))
            if p is not None:
                poses[int(f)] = np.asarray(p, dtype=np.float64)
        d = L.track_dims(tm, int(tid))
        return _TrackActor(key, poses, d, L.actor_class(d))

    ego = _mk(int(ego_tid), "ego")
    threat = _mk(int(threat_tid), "threat") if threat_tid is not None else None
    if threat is None or len(threat.poses) < 2:
        return {
            "primary_trigger": "ego_emergency_braking" if "brake" in str(scenario)
            else "unclassified_conflict",
            "trigger_confidence": 0.5,
            "trigger_frame": int(frames[0]),
            "trigger_time_s": 0.0,
            "visibility": {"status": "no_pair", "frames_evaluated": 0},
            "causal_chain": [],
        }
    others = [_mk(int(t), f"other_{int(t)}") for t in other_tids
              if int(t) not in (int(ego_tid), int(threat_tid))]
    rig = CameraRig(tm, renderer, ego)
    return build_causal_labels(ego, threat, others, frames, float(fps), str(scenario),
                               dict(design or {}), rig, map_info=map_info,
                               impact_frame=impact_frame)


class CameraRig:
    """Ego camera per frame: ``pose(frame) @ cam_rel`` with the scene intrinsics."""

    def __init__(self, tm, renderer, ego_actor=None):
        self.tm = tm
        self.renderer = renderer
        self.ego_actor = ego_actor
        self.K, self.width, self.height = None, 0.0, 0.0
        d = L.load_ego_json(renderer.scene_path, 0)
        if d:
            self.K = np.asarray(d["camera_intrinsics"], dtype=np.float64)
            cam = d.get("camera") or {}
            self.width = float(cam.get("width") or 0)
            self.height = float(cam.get("height") or 0)
        self.cam_rel = None
        if getattr(tm, "ego_track_id", None):
            s = tm.synthetic_tracks.get(int(tm.ego_track_id)) or {}
            self.cam_rel = s.get("cam_rel")

    def at(self, frame: int) -> Optional[Dict[str, np.ndarray]]:
        if self.K is None or self.width <= 0:
            return None
        c2w = None
        # The ego actor passed to the labeller is the authoritative pose (it may
        # be edited by B1 or time-shifted by B2/B3).  The real camera pose is
        # only a fallback when no ego actor is supplied.
        if self.ego_actor is not None and self.cam_rel is not None:
            pose = self.ego_actor.poses.get(int(frame))
            if pose is not None:
                c2w = np.asarray(pose, np.float64) @ np.asarray(self.cam_rel, np.float64)
        if c2w is None:
            try:
                c2w = self.tm.get_ego_camera(int(frame))
            except Exception:  # noqa: BLE001
                c2w = None
        if c2w is None:
            return None
        return {"c2w": np.asarray(c2w, np.float64), "K": self.K,
                "width": self.width, "height": self.height}


# ---------------------------------------------------------------------------
# pair metrics
# ---------------------------------------------------------------------------


def pair_metrics(ego, threat, frames: Sequence[int], fps: float) -> Dict[str, Any]:
    frames = [int(f) for f in frames]
    dists = {}
    for f in frames:
        pa, pb = ego.poses.get(f), threat.poses.get(f)
        if pa is None or pb is None:
            continue
        dists[f] = float(np.linalg.norm(np.asarray(pa)[:3, 3] - np.asarray(pb)[:3, 3]))
    if not dists:
        return {"available": False}
    fs = sorted(dists)
    dt = 1.0 / float(fps)
    ttc, closing = {}, {}
    for i, f in enumerate(fs):
        if i == 0:
            a, b = fs[0], fs[1]
        elif i == len(fs) - 1:
            a, b = fs[-2], fs[-1]
        else:
            a, b = fs[i - 1], fs[i + 1]
        c = (dists[a] - dists[b]) / ((b - a) * dt)
        closing[f] = c
        if c > 0.5 and dists[f] > 1.0:
            ttc[f] = dists[f] / c

    collision_frame = None
    for f in fs:
        pa, pb = ego.poses.get(f), threat.poses.get(f)
        if pa is None or pb is None:
            continue
        hit, _ = L.footprints_overlap(np.asarray(pa), ego.dims, np.asarray(pb), threat.dims)
        if hit:
            collision_frame = f
            break
    horizon_end = collision_frame if collision_frame is not None else fs[-1]
    pre = [f for f in fs if f < horizon_end]
    ttc_pre = {f: v for f, v in ttc.items() if f < (collision_frame if collision_frame is not None else fs[-1] + 1)}
    trigger = None
    for f in pre:
        if ttc_pre.get(f) is not None and ttc_pre[f] <= 3.0:
            trigger = f
            break
    ttc_min = min(ttc_pre.values()) if ttc_pre else None
    ttc_at_trigger = ttc_pre.get(trigger) if trigger is not None else None
    gap_at_trigger = None
    req_decel = None
    if trigger is not None:
        gap_at_trigger = max(0.1, dists[trigger] - 0.5 * (float(ego.dims[2]) + float(threat.dims[2])))
        c = max(0.0, closing.get(trigger, 0.0))
        req_decel = c * c / (2.0 * gap_at_trigger)
    # geometry from heading at the earliest common frame
    f0 = fs[0]
    pa, pb = ego.poses.get(f0), threat.poses.get(f0)
    geom = "unknown"
    heading_diff = None
    lateral = None
    if pa is not None and pb is not None:
        ya, yb = L.yaw_of(np.asarray(pa)), L.yaw_of(np.asarray(pb))
        heading_diff = abs((math.degrees(yb - ya) + 180.0) % 360.0 - 180.0)
        d = np.asarray(pb)[:3, 3] - np.asarray(pa)[:3, 3]
        right = L.right_of(ya)
        lateral = float(np.dot(np.array([d[0], d[2]]), right))
        if heading_diff >= 135.0:
            geom = "head-on"
        elif heading_diff <= 45.0:
            geom = "rear" if abs(lateral) <= 1.8 else "side"
        else:
            geom = "crossing"
    return {
        "available": True,
        "frames": fs,
        "distances": dists,
        "min_distance": float(min(dists.values())),
        "min_distance_frame": int(min(dists, key=dists.get)),
        "ttc": ttc,
        "ttc_min_s": None if ttc_min is None else round(float(ttc_min), 3),
        "trigger_frame": trigger,
        "ttc_at_trigger_s": None if ttc_at_trigger is None else round(float(ttc_at_trigger), 3),
        "collision_frame": collision_frame,
        "required_decel_mps2": None if req_decel is None else round(float(req_decel), 3),
        "gap_at_trigger_m": None if gap_at_trigger is None else round(float(gap_at_trigger), 3),
        "geometry": geom,
        "heading_diff_deg": None if heading_diff is None else round(float(heading_diff), 2),
        "lateral_offset_m": None if lateral is None else round(float(lateral), 3),
    }


# ---------------------------------------------------------------------------
# speed limit
# ---------------------------------------------------------------------------


def load_speed_limit(scene_path: str, scene_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Nearest lane speed limit from the HD map, if present."""
    candidates = []
    if scene_id:
        candidates.append(os.path.join(os.path.dirname(os.path.dirname(scene_path)),
                                       "data", "waymo14", "processed", "validation",
                                       str(scene_id), "map", "lane_graph.json"))
    sid = os.path.basename(os.path.normpath(scene_path))
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    candidates.append(os.path.join(root, "data", "waymo14", "processed", "validation",
                                   sid, "map", "lane_graph.json"))
    for p in candidates:
        if not os.path.isfile(p):
            continue
        try:
            g = json.load(open(p, encoding="utf-8"))
            pts, limits = [], []
            for _nid, nd in (g.get("nodes") or {}).items():
                lim = float(nd.get("speed_limit_mph") or 0.0)
                for q in (nd.get("centerline") or [])[::5]:
                    pts.append((float(q[0]), float(q[2])))
                    limits.append(lim)
            if pts:
                return {"points": np.asarray(pts, dtype=np.float64),
                        "limits_mph": np.asarray(limits, dtype=np.float64),
                        "source": p}
        except Exception:  # noqa: BLE001
            continue
    return None


def speed_limit_at(map_info: Optional[Dict[str, Any]], x: float, z: float) -> Optional[float]:
    if not map_info:
        return None
    pts = map_info["points"]
    d2 = (pts[:, 0] - float(x)) ** 2 + (pts[:, 1] - float(z)) ** 2
    i = int(np.argmin(d2))
    if float(np.sqrt(d2[i])) > 12.0:
        return None
    mph = float(map_info["limits_mph"][i])
    return None if mph <= 0 else float(mph * 0.44704)


# ---------------------------------------------------------------------------
# trigger classification
# ---------------------------------------------------------------------------


def _lateral_displacement(actor, frames: Sequence[int]) -> float:
    fs = [f for f in frames if f in actor.poses]
    if len(fs) < 2:
        return 0.0
    p0, p1 = np.asarray(actor.poses[fs[0]]), np.asarray(actor.poses[fs[-1]])
    yaw0 = L.yaw_of(p0)
    d = p1[:3, 3] - p0[:3, 3]
    return abs(float(np.dot(np.array([d[0], d[2]]), L.right_of(yaw0))))


def classify_trigger(scenario: str, ego, threat, metrics: Dict[str, Any],
                     visibility: Dict[str, Any], design: Dict[str, Any]) -> Dict[str, Any]:
    primary = None
    evidence: Dict[str, Any] = {}
    confidence = 0.85
    geom = str(metrics.get("geometry") or "unknown")
    sc = str(scenario or "")
    lat_disp = _lateral_displacement(threat, sorted(threat.poses))
    occ_s = float(visibility.get("occluded_before_impact_s") or 0.0)
    lead_brake = float(design.get("brake_decel_lead") or design.get("brake_decel") or 0.0)
    reaction = float(design.get("reaction_delay_ego_s") or design.get("reaction_delay_s") or 0.0)

    if "cut-in" in sc or "cutin" in sc or (lat_disp >= 1.5 and geom in ("rear", "side")):
        primary = "cut_in"
        evidence = {"lateral_displacement_m": round(float(lat_disp), 3),
                    "geometry": geom}
        confidence = 0.92 if "cut-in" in sc or "cutin" in sc else 0.75
    elif "occluded" in sc and ("pedestrian" in sc or "ped" in sc):
        primary = "occluded_crossing"
        evidence = {"occluded_before_impact_s": round(occ_s, 3),
                    "template_occlusion": True}
        confidence = 0.85
    elif "pedestrian" in sc or sc.startswith("ped-"):
        primary = "pedestrian_crossing"
        evidence = {"geometry": geom, "class": threat.class_name}
        confidence = 0.9
    elif geom == "head-on" or "head-on" in sc or "headon" in sc:
        primary = "oncoming_lane_encroachment"
        evidence = {"geometry": "head-on",
                    "lateral_offset_m": metrics.get("lateral_offset_m")}
        confidence = 0.9
    elif geom == "crossing" or "tbone" in sc or "intersection" in sc:
        if occ_s >= 0.3:
            primary = "occluded_crossing"
            evidence = {"occluded_before_impact_s": round(occ_s, 3)}
        else:
            primary = "crossing_encroachment"
            evidence = {"geometry": "crossing"}
        confidence = 0.88
    elif geom == "rear" or "rear-end" in sc:
        if "stopped" in sc:
            primary = "rear_end_inattention"
            evidence = {"stationary_lead": True, "reaction_delay_s": round(float(reaction), 3)}
            confidence = 0.88
        elif lead_brake >= 3.5:
            primary = "lead_hard_brake"
            evidence = {"lead_brake_decel_mps2": round(float(lead_brake), 3)}
            confidence = 0.93
        else:
            primary = "rear_end_inattention"
            evidence = {"reaction_delay_s": round(float(reaction), 3)}
            confidence = 0.8
    elif "hard-brake" in sc:
        primary = "ego_emergency_braking"
        evidence = {"brake_decel_mps2": round(float(lead_brake), 3)}
        confidence = 0.9
    elif geom == "side":
        primary = "side_swipe"
        evidence = {"lateral_offset_m": metrics.get("lateral_offset_m")}
        confidence = 0.75
    elif "signal" in sc or design.get("signal_violation"):
        primary = "signal_violation"
        evidence = {"signal_state": design.get("signal_state")}
        confidence = 0.9
    else:
        primary = "unclassified_conflict"
        confidence = 0.2
    return {"primary": primary, "confidence": round(float(confidence), 3), "evidence": evidence}


def contributing_factors(ego, threat, metrics: Dict[str, Any], design: Dict[str, Any],
                         visibility: Dict[str, Any], speed_limit_mps: Optional[float],
                         surface_mu: Optional[float]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    v = float(design.get("v_ego0") or design.get("v0") or 0.0)
    if speed_limit_mps and v > speed_limit_mps * 1.1:
        out.append({"factor": "speeding", "value": round(v, 2),
                    "limit": round(float(speed_limit_mps), 2)})
    gap = float(design.get("initial_bumper_gap_m") or 0.0)
    if 0.0 < gap < max(0.6, v * 1.0):
        out.append({"factor": "tailgating", "gap_m": round(gap, 2),
                    "headway_s": round(gap / max(1e-3, v), 2)})
    req = metrics.get("required_decel_mps2")
    if req is not None and float(req) > 4.0:
        out.append({"factor": "late_braking", "required_decel_mps2": round(float(req), 2)})
    occ = float(visibility.get("occluded_before_impact_s") or 0.0)
    off = float(visibility.get("out_of_frustum_before_impact_s") or 0.0)
    if occ >= 0.3 or off >= 0.3:
        out.append({"factor": "limited_visibility",
                    "occluded_s": round(occ, 2), "out_of_frustum_s": round(off, 2)})
    reaction = float(design.get("reaction_delay_ego_s") or design.get("reaction_delay_s") or 0.0)
    if reaction >= 0.8:
        out.append({"factor": "distraction", "reaction_delay_s": round(reaction, 2)})
    if surface_mu is not None and float(surface_mu) < 0.5:
        out.append({"factor": "wet_surface", "friction_mu": round(float(surface_mu), 2)})
    if threat.class_name in ("pedestrian", "two_wheeler"):
        out.append({"factor": "vulnerable_road_user", "class": threat.class_name})
    return out


# ---------------------------------------------------------------------------
# visibility intervals
# ---------------------------------------------------------------------------


def _runs(flags: List[Tuple[int, bool]], fps: float = 10.0) -> List[Dict[str, Any]]:
    out = []
    cur = None
    for f, v in flags:
        if cur is None or cur["visible"] != v:
            if cur is not None:
                cur["end_frame"] = prev
                cur["duration_s"] = round((cur["end_frame"] - cur["start_frame"] + 1) / float(fps), 2)
                out.append(cur)
            cur = {"visible": bool(v), "start_frame": int(f)}
        prev = int(f)
    if cur is not None:
        cur["end_frame"] = prev
        cur["duration_s"] = round((cur["end_frame"] - cur["start_frame"] + 1) / float(fps), 2)
        out.append(cur)
    return out


def build_causal_labels(ego, threat, others: Sequence[Any], frames: Sequence[int], fps: float,
                        scenario: str, design: Dict[str, Any], camera_rig: CameraRig,
                        map_info: Optional[Dict[str, Any]] = None,
                        surface_mu: Optional[float] = None,
                        impact_frame: Optional[int] = None) -> Dict[str, Any]:
    frames = [int(f) for f in frames]
    metrics = pair_metrics(ego, threat, frames, fps)
    impact = impact_frame if impact_frame is not None else metrics.get("collision_frame")

    per_actor: Dict[str, Any] = {}
    flags: List[Tuple[int, bool]] = []
    occluded_before = 0
    offscreen_before = 0
    threat_name = threat.key
    for f in frames:
        cam = camera_rig.at(f)
        if cam is None:
            continue
        tp = threat.poses.get(f)
        if tp is None:
            continue
        proj = project_bbox(cam, np.asarray(tp), threat.dims)
        occl = is_occluded(cam["c2w"][:3, 3], np.asarray(tp), threat.dims,
                           [(np.asarray(a.poses[f]), a.dims) for a in others
                            if a.key != threat.key and f in a.poses])
        vis = bool(proj["visible"] and not occl)
        flags.append((f, vis))
        per_actor.setdefault(threat_name, []).append(
            {"frame": int(f), "visible": vis, "in_frustum": bool(proj["visible"]),
             "occluded": bool(occl), "corners_inside": proj["corners_inside"],
             "uv_bbox": proj["uv_bbox"]})
        if not vis and impact is not None and f < int(impact):
            if occl:
                occluded_before += 1
            else:
                offscreen_before += 1

    runs = _runs(flags, fps) if flags else []
    visible_frames = [f for f, v in flags if v]
    reveal = None
    # first visible frame after a >=2-frame occlusion run
    for i, run in enumerate(runs):
        if run["visible"] and i > 0 and not runs[i - 1]["visible"] and runs[i - 1]["duration_s"] >= 0.2:
            reveal = int(run["start_frame"])
            break
    vis_before = [f for f, v in flags if v and (impact is None or f <= int(impact))]
    vis_summary = {
        "frames_evaluated": len(flags),
        "visible_frames": len(visible_frames),
        "visible_ratio": round(len(visible_frames) / max(1, len(flags)), 3),
        "visibility_start_frame": int(visible_frames[0]) if visible_frames else None,
        "visibility_end_frame": int(visible_frames[-1]) if visible_frames else None,
        "reveal_frame": reveal,
        "occluded_before_impact_s": round(occluded_before / float(fps), 2),
        "out_of_frustum_before_impact_s": round(offscreen_before / float(fps), 2),
        "visible_before_impact_s": round(len(vis_before) / float(fps), 2),
        "intervals": runs,
        "occlusion_checked": "dynamic_only",
        "static_occluders_checked": False,
    }

    trig = classify_trigger(scenario, ego, threat, metrics, vis_summary, design)
    # trigger frame: conflict onset is the later of TTC<=3 onset and reveal
    trig_frame = metrics.get("trigger_frame")
    if reveal is not None and (trig_frame is None or int(reveal) > int(trig_frame)):
        trig_frame = int(reveal)
    if trig_frame is None and impact is not None:
        trig_frame = max(0, int(impact) - max(1, int(round(0.3 * fps))))
    p0 = ego.poses.get(frames[0])
    sl = None
    if p0 is not None:
        sl = speed_limit_at(map_info, float(p0[0, 3]), float(p0[2, 3]))
    factors = contributing_factors(ego, threat, metrics, design, vis_summary, sl, surface_mu)

    chain = []
    if reveal is not None:
        chain.append({"frame": int(reveal), "t": round(reveal / fps, 2), "event": "reveal",
                      "evidence": "first visible frame after occlusion"})
    if trig_frame is not None:
        chain.append({"frame": int(trig_frame), "t": round(trig_frame / fps, 2),
                      "event": "conflict_onset",
                      "evidence": {"ttc_s": metrics.get("ttc_at_trigger_s"),
                                   "geometry": metrics.get("geometry")}})
    if impact is not None:
        chain.append({"frame": int(impact), "t": round(impact / fps, 2), "event": "impact",
                      "evidence": {"required_decel_mps2": metrics.get("required_decel_mps2")}})
    if impact is not None:
        chain.append({"frame": min(int(frames[-1]), int(impact) + max(1, int(fps * 0.3))),
                      "t": round(min(int(frames[-1]), int(impact) + max(1, int(fps * 0.3))) / fps, 2),
                      "event": "post_impact",
                      "evidence": "inelastic response / deceleration"})

    return {
        "primary_trigger": trig["primary"],
        "trigger_confidence": trig["confidence"],
        "trigger_evidence": trig["evidence"],
        "trigger_frame": None if trig_frame is None else int(trig_frame),
        "trigger_time_s": None if trig_frame is None else round(trig_frame / fps, 2),
        "contributing_factors": factors,
        "speed_limit_mps": None if sl is None else round(float(sl), 2),
        "ttc_min_s": metrics.get("ttc_min_s"),
        "ttc_at_trigger_s": metrics.get("ttc_at_trigger_s"),
        "required_decel_mps2": metrics.get("required_decel_mps2"),
        "min_distance_m": round(float(metrics.get("min_distance", 0.0)), 3),
        "collision_frame": impact,
        "geometry": metrics.get("geometry"),
        "visibility": vis_summary,
        "per_actor_visibility": per_actor,
        "causal_chain": chain,
        "pair_metrics": {k: v for k, v in metrics.items()
                         if k not in ("frames", "distances", "ttc")},
    }
