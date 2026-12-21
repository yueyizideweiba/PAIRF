"""三模块批量评测：生成真实感 / 相态一致性 / 判据稳健性 / 规避成功率。

指标只做“可复算”的数值，不靠看图：
  - 运动学：max_speed / accel / jerk / yaw_rate / step / penetration / coverage；
  - 相态：warning→danger→occurrence→impact 的顺序、各区长、compressed/skipped、LRP；
  - 生成：trace 步数、schema 参数个数、target 达成率、接触几何；
  - 判据：区域分布、P(occurrence)、翻转率（蒙特卡洛）；
  - 控制：crash_avoided / mitigated / success_rate / max_decel / max_lat / jerk / 耗时。
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

import phase_zones as P
from dggt.scene_edit.collision_physics import check_collision, collision_context


def _track_series(tm, tid: int, frames: List[int], fps: float):
    poses = []
    for f in frames:
        p = tm.get_track_pose(int(tid), int(f))
        if p is not None:
            poses.append((int(f), np.asarray(p, dtype=np.float64)))
    return poses


def kinematic_metrics(tm, tracks: Iterable[int], frames: List[int], fps: float) -> Dict[str, Any]:
    frames = [int(f) for f in frames]
    dt = 1.0 / float(fps)
    out = {"max_speed": 0.0, "max_accel": 0.0, "max_accel_vector": 0.0,
           "max_jerk": 0.0, "max_yaw_rate": 0.0, "max_step": 0.0,
           "direction_flips": 0, "min_coverage": 1.0, "n_tracks": 0}
    for tid in tracks:
        poses = _track_series(tm, tid, frames, fps)
        if not poses:
            continue
        out["n_tracks"] += 1
        out["min_coverage"] = min(out["min_coverage"], len(poses) / max(1, len(frames)))
        cs = np.array([p[:3, 3] for _, p in poses], dtype=np.float64)
        fs = [f for f, _ in poses]
        # 只对**连续帧**做差分：缺帧/外推帧的跨度不同，直接除法会把加速度放大几十倍
        vel = []          # [(frame, v_vector)]
        acc = []          # [(frame, a_vector)]
        sacc = []         # [(frame, scalar_accel)]
        for i in range(1, len(cs)):
            df = fs[i] - fs[i - 1]
            if df != 1:
                continue
            v = (cs[i] - cs[i - 1]) * fps
            vel.append((fs[i], v))
            out["max_speed"] = max(out["max_speed"], float(np.linalg.norm(v)))
            out["max_step"] = max(out["max_step"], float(np.linalg.norm(cs[i] - cs[i - 1])))
        for i in range(1, len(vel)):
            if vel[i][0] - vel[i - 1][0] != 1:
                continue
            a = (vel[i][1] - vel[i - 1][1]) * fps
            acc.append((vel[i][0], a))
            out["max_accel_vector"] = max(out["max_accel_vector"], float(np.linalg.norm(a)))
            # 标量加速度（速度模长的变化）：与 quality_report 的 motion_physical 同口径；
            # 方向反转（速度向量点积<0）单独计数，作为"抖动"证据，不混进 physical_valid。
            a_sc = (float(np.linalg.norm(vel[i][1])) - float(np.linalg.norm(vel[i - 1][1]))) * fps
            sacc.append((vel[i][0], a_sc))
            out["max_accel"] = max(out["max_accel"], abs(a_sc))
            if float(np.dot(vel[i][1], vel[i - 1][1])) < 0 and float(np.linalg.norm(vel[i][1])) > 2.0:
                out["direction_flips"] += 1
        for i in range(1, len(sacc)):
            if sacc[i][0] - sacc[i - 1][0] != 1:
                continue
            j = (sacc[i][1] - sacc[i - 1][1]) * fps
            out["max_jerk"] = max(out["max_jerk"], abs(float(j)))
        # 航向/单帧位移（只对连续帧）
        for i in range(1, len(poses)):
            if fs[i] - fs[i - 1] != 1:
                continue
            y0 = math.atan2(poses[i - 1][1][0, 2], poses[i - 1][1][2, 2])
            y1 = math.atan2(poses[i][1][0, 2], poses[i][1][2, 2])
            dy = abs((y1 - y0 + math.pi) % (2 * math.pi) - math.pi)
            out["max_yaw_rate"] = max(out["max_yaw_rate"], dy * fps)
    return {k: round(float(v), 4) if isinstance(v, float) else v for k, v in out.items()}


def max_penetration(tm, tracks: Iterable[int], frames: List[int]) -> Dict[str, Any]:
    """窗口内任意一对参与者的最大 OBB 穿透深度（含零间隙接触）。"""
    tracks = [int(t) for t in tracks]
    worst, pair, frame = 0.0, None, None
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            da = P._dims(tm, tracks[i])
            db = P._dims(tm, tracks[j])
            # 行人是软体，穿透深度指标不适用（与 quality_report 的 N/A 口径一致）
            if P._class_of(da) == "pedestrian" or P._class_of(db) == "pedestrian":
                continue
            ca = tm.get_collision_shape(tracks[i]) if hasattr(tm, "get_collision_shape") else None
            cb = tm.get_collision_shape(tracks[j]) if hasattr(tm, "get_collision_shape") else None
            with collision_context(ca, cb):
                for f in frames:
                    pa = tm.get_track_pose(tracks[i], int(f))
                    pb = tm.get_track_pose(tracks[j], int(f))
                    if pa is None or pb is None:
                        continue
                    hit, depth = check_collision(np.asarray(pa, dtype=np.float32), da,
                                                 np.asarray(pb, dtype=np.float32), db)
                    if hit and (pair is None or float(depth) > worst):
                        worst, pair, frame = max(0.0, float(depth)), (tracks[i], tracks[j]), int(f)
    return {"max_penetration": round(worst, 4), "worst_pair": pair, "worst_frame": frame}


def phase_consistency(pa: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """相态顺序/边界/时长自洽性检查。"""
    pa = pa or {}
    timeline = pa.get("timeline") or []
    sm = pa.get("summary") or {}
    if not timeline:
        return {"ok": False, "reason": "no_timeline"}
    zones = [e.get("zone") for e in timeline]
    first = {}
    for e in timeline:
        first.setdefault(e.get("zone"), int(e["frame"]))
    order = {P.ZONE_SAFE: 0, P.ZONE_OCCLUDED: 0, P.ZONE_WARNING: 1,
             P.ZONE_DANGER: 2, P.ZONE_OCCURRENCE: 3, P.ZONE_IMPACT: 4}
    issues = []
    # impact 之前必须有 occurrence（事故必然经过“已不可避免”状态）
    if P.ZONE_IMPACT in first and P.ZONE_OCCURRENCE not in first:
        issues.append("impact_without_occurrence")
    # 各区的首帧应有序（允许 skipped：没有 warning）
    seq = [z for z in (P.ZONE_WARNING, P.ZONE_DANGER, P.ZONE_OCCURRENCE, P.ZONE_IMPACT) if z in first]
    if any(first[seq[i]] > first[seq[i + 1]] for i in range(len(seq) - 1)):
        issues.append("zone_order_inverted")
    # impact 之后不应再出现 warning/danger（除非轨迹缺帧）
    if P.ZONE_IMPACT in zones:
        tail = zones[zones.index(P.ZONE_IMPACT) + 1:]
        if any(z in (P.ZONE_WARNING, P.ZONE_DANGER) for z in tail):
            issues.append("post_impact_regression")
    w_n = int((sm.get("zone_frames") or {}).get("warning", 0))
    comp, skip = bool(sm.get("compressed_warning")), bool(sm.get("skipped_warning"))
    if comp and skip:
        issues.append("compressed_and_skipped")
    return {"ok": not issues, "issues": issues, "first_frames": first,
            "zone_durations_s": sm.get("zone_durations_s"),
            "event": sm.get("event"), "compressed": comp, "skipped": skip,
            "latest_reaction_frame": sm.get("latest_reaction_frame")}


def evaluate_generation(result: Dict[str, Any], tm, fps: float = 10.0) -> Dict[str, Any]:
    """对一次 `corner_case.generate` 的结果做多维评测。"""
    frames = list(range(int(result.get("start_frame", 0)),
                        int(result.get("start_frame", 0)) + int(result.get("num_frames", 0)) + 1))
    tracks = list(dict.fromkeys((result.get("affected_tracks") or []) + (result.get("synthesized_tracks") or [])))
    kin = kinematic_metrics(tm, tracks, frames, fps) if tracks else {}
    pen = max_penetration(tm, tracks, frames) if len(tracks) >= 2 else {"max_penetration": 0.0}
    pc = phase_consistency(result.get("phase_analysis"))
    physical = {
        "speed": kin.get("max_speed", 0.0) <= 45.0,
        "accel": kin.get("max_accel", 0.0) <= 12.0,
        "jerk": kin.get("max_jerk", 0.0) <= 40.0,
        "yaw_rate": kin.get("max_yaw_rate", 0.0) <= 1.2,
        "step": kin.get("max_step", 0.0) <= 12.0,
        "penetration": pen.get("max_penetration", 0.0) <= 1.0,
        "coverage": kin.get("min_coverage", 1.0) >= 0.85,
    }
    trace = result.get("plan_trace") or []
    tr = result.get("target_report") or {}
    return {
        "scenario_type": result.get("scenario_type"),
        "kinematics": kin,
        "penetration": pen,
        "phase": pc,
        "physical_checks": physical,
        "physical_valid": all(physical.values()),
        "event_exists": bool((result.get("phase_analysis") or {}).get("summary", {}).get("event")
                             not in (None, "none")),
        "trace_steps": len(trace),
        "has_trace": bool(trace),
        "sampling_n": len(result.get("sampling_params") or {}),
        "target": tr,
    }


def aggregate(reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(reports)
    if not n:
        return {"n": 0}
    valid = sum(1 for r in reports if r.get("physical_valid"))
    events = sum(1 for r in reports if r.get("event_exists"))
    traces = sum(1 for r in reports if r.get("has_trace"))
    target_checked = [r["target"] for r in reports if (r.get("target") or {}).get("checks")]
    target_pass = sum(1 for t in target_checked if t.get("passed"))
    def _stat(key, sub=None):
        vals = []
        for r in reports:
            v = (r.get("kinematics") or {}).get(key) if sub is None else ((r.get(sub) or {}).get(key))
            if v is not None:
                vals.append(float(v))
        return {"mean": round(float(np.mean(vals)), 4), "max": round(float(np.max(vals)), 4)} if vals else None
    return {
        "n": n,
        "physical_valid_rate": round(valid / n, 4),
        "event_rate": round(events / n, 4),
        "trace_rate": round(traces / n, 4),
        "target_pass_rate": round(target_pass / len(target_checked), 4) if target_checked else None,
        "target_checked": len(target_checked),
        "max_speed": _stat("max_speed"), "max_accel": _stat("max_accel"),
        "max_jerk": _stat("max_jerk"), "max_yaw_rate": _stat("max_yaw_rate"),
        "max_step": _stat("max_step"),
        "max_penetration": _stat("max_penetration", sub="penetration"),
        "direction_flips": int(sum((r.get("kinematics") or {}).get("direction_flips", 0) for r in reports)),
        "max_accel_vector": _stat("max_accel_vector"),
    }


def benchmark_evasion(cases: List[Dict[str, Any]], tm_factory, fps: float = 10.0,
                      controllers=("open_loop", "closed_loop"),
                      params: Optional[Dict[str, Any]] = None,
                      **ctrl_kwargs) -> Dict[str, Any]:
    """在合成状态矩阵上对比开环/闭环规避。

    cases: [{"name": str, "gap": float, "v1": float, "v2": float, "yaw2": float,
             "frames": [..]}]
    tm_factory(case) -> FakeTM
    """
    out = {}
    for ctrl in controllers:
        rows = []
        t0 = time.time()
        for case in cases:
            tm = tm_factory(case)
            frames = list(case.get("frames") or range(0, 23))
            try:
                r = P.apply_evasion(tm, 1, [2], frames, fps, params=params,
                                    controller=ctrl, **ctrl_kwargs)
            except Exception as e:  # noqa: BLE001
                rows.append({"case": case.get("name"), "ok": False, "error": str(e)})
                continue
            m = r.get("metrics") or {}
            rows.append({
                "case": case.get("name"), "gap": case.get("gap"),
                "ok": bool(r.get("ok")), "before_zone": r.get("before_zone"),
                "after_zone": r.get("after_zone"), "action": r.get("action"),
                "before_collides": bool(r.get("before_collides")),
                "after_collides": bool(r.get("after_collides")),
                "crash_avoided": bool(r.get("crash_avoided")),
                "near_miss_improved": bool(r.get("near_miss_improved")),
                "max_decel": float(m.get("max_decel") or 0.0),
                "max_lat_accel": float(m.get("max_lat_accel") or 0.0),
                "max_jerk": float(m.get("max_jerk") or 0.0),
                "min_pred_distance": float(m.get("min_pred_distance") or 0.0),
            })
        conflicts = [r for r in rows if r.get("before_collides")]
        feasible = [r for r in conflicts if r.get("before_zone") not in ("occurrence", "impact")]
        success = sum(1 for r in conflicts if r.get("crash_avoided"))
        feas_success = sum(1 for r in feasible if r.get("crash_avoided"))
        out[ctrl] = {
            "n": len(rows), "n_conflict": len(conflicts),
            "n_feasible": len(feasible), "n_feasible_success": feas_success,
            "feasible_success_rate": round(feas_success / len(feasible), 4) if feasible else None,
            "success_rate": round(success / len(conflicts), 4) if conflicts else None,
            "n_success": success,
            "mean_max_decel": round(float(np.mean([r["max_decel"] for r in rows])), 4) if rows else None,
            "mean_max_lat": round(float(np.mean([r["max_lat_accel"] for r in rows])), 4) if rows else None,
            "elapsed_s": round(time.time() - t0, 2),
            "rows": rows,
        }
    return out
