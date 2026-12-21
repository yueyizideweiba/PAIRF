# -*- coding: utf-8 -*-
"""4DGS / TrackManager 场景 → 统一 SceneWindow 适配器。

目的：让现有 Studio 场景以后能复用同一套新算法，但 4DGS **不是**四数据集实验的依赖。
本适配器只依赖 TrackManager 的四个方法（`get_track_pose / get_track_dimensions /
track_to_frames / num_frames`），不碰高斯、不碰渲染。

地图：TrackManager 场景可能带高精地图（`scene_path` 下 waymo map）。能读到就声明
`map_status=available`；读不到就 `unavailable`，不编造车道。
遮挡：优先用调用方显式给的几何/首次可见帧；否则 `none`。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .scene_contract import (COORDINATE_FRAME, SCHEMA_VERSION, MapData, OcclusionSpec,
                             SceneWindow, SceneWindowError, TrackState, assert_valid)

BUILDER_VERSION = "track-manager-adapter/1.0.0"


def _yaw_of(pose: np.ndarray) -> float:
    m = np.asarray(pose, dtype=np.float64)
    return float(math.atan2(float(m[0, 2]), float(m[2, 2])))


def _pos_of(pose: np.ndarray) -> Tuple[float, float]:
    m = np.asarray(pose, dtype=np.float64)
    return float(m[0, 3]), float(m[2, 3])


def _track_frames(tm, tid: int) -> List[int]:
    tf = getattr(tm, "track_to_frames", None) or {}
    if int(tid) in tf:
        return sorted(int(f) for f in tf[int(tid)].keys())
    out = []
    for f in range(int(getattr(tm, "num_frames", 0) or 0)):
        if tm.get_track_pose(int(tid), f) is not None:
            out.append(f)
    return out


def _velocity(tm, tid: int, frame: int, fps: float) -> Tuple[float, float]:
    p1 = tm.get_track_pose(int(tid), int(frame))
    p0 = tm.get_track_pose(int(tid), int(frame) - 1)
    if p1 is None:
        return (0.0, 0.0)
    if p0 is None:
        p2 = tm.get_track_pose(int(tid), int(frame) + 1)
        if p2 is None:
            return (0.0, 0.0)
        p0, p1, dt = np.asarray(p1, float), np.asarray(p2, float), 1.0 / fps
    else:
        dt = 1.0 / fps
    a = _pos_of(p0)
    b = _pos_of(p1)
    return ((b[0] - a[0]) / dt, (b[1] - a[1]) / dt)


def _accel(tm, tid: int, frame: int, fps: float) -> Tuple[float, float]:
    v_now = _velocity(tm, tid, frame, fps)
    v_prev = _velocity(tm, tid, max(0, frame - 1), fps)
    dt = 1.0 / fps
    return ((v_now[0] - v_prev[0]) / dt, (v_now[1] - v_prev[1]) / dt)


def map_from_track_manager(tm) -> MapData:
    """尽力读取高精地图；失败即 unavailable（不编造车道）。"""
    scene_path = getattr(tm, "scene_path", None)
    if not scene_path:
        return MapData(status="unavailable", source=None,
                       note="TrackManager 没有 scene_path，无法读取地图")
    try:
        from lane_map import get_lane_map
        lm = get_lane_map(str(scene_path))
        if lm is None:
            return MapData(status="unavailable", source=str(scene_path),
                           note="场景没有可用车道图")
        lanes = getattr(lm, "lanes", None)
        if lanes is None and hasattr(lm, "to_dict"):
            lanes = (lm.to_dict() or {}).get("lanes")
        lanes = list(lanes or [])
        if not lanes:
            return MapData(status="unavailable", source=str(scene_path),
                           note="车道图为空，按 unavailable 处理")
        return MapData(status="available", source=str(scene_path), lanes=lanes[:500],
                       note="来自 scene_path 的 waymo 车道图")
    except Exception as exc:  # noqa: BLE001
        return MapData(status="unavailable", source=str(scene_path),
                       note="读取车道图失败：%r" % (exc,))


def build_window(tm, ego_id: int, current_frame: int,
                 history_frames: Optional[int] = None,
                 future_frames: Optional[int] = None,
                 history_s: float = 2.0, future_s: float = 3.0,
                 map_data: Optional[MapData] = None,
                 occlusion: Optional[OcclusionSpec] = None,
                 require_future: bool = True,
                 offline_gt_masking: bool = False) -> SceneWindow:
    """把 TrackManager 场景裁成统一窗口（与 LevelX 适配器同 schema）。"""
    fps = float(getattr(tm, "fps", 10.0) or 10.0)
    nf = int(getattr(tm, "num_frames", 0) or 0)
    cur = int(current_frame)
    if nf and (cur < 0 or cur >= nf):
        raise SceneWindowError("frame_out_of_range",
                               "current_frame=%d 超出 [0,%d)" % (cur, nf),
                               {"current_frame": cur, "num_frames": nf})
    hist_n = int(history_frames) if history_frames is not None else int(round(history_s * fps))
    fut_n = int(future_frames) if future_frames is not None else int(round(future_s * fps))
    hist_frames = list(range(max(0, cur - max(1, hist_n) + 1), cur + 1))
    fut_frames = [f for f in range(cur + 1, cur + 1 + max(1, fut_n)) if (not nf or f < nf)]
    if require_future and not fut_frames:
        raise SceneWindowError("insufficient_future",
                               "当前帧 %d 之后没有未来帧" % cur)
    ids = []
    try:
        tf = getattr(tm, "track_to_frames", None) or {}
        ids = [int(k) for k in tf.keys()]
    except Exception:  # noqa: BLE001
        ids = []
    if int(ego_id) not in ids:
        # 兼容只有 synthetic_tracks 的实现
        ids = [int(k) for k in (getattr(tm, "synthetic_tracks", {}) or {}).keys()]
    if int(ego_id) not in ids:
        raise SceneWindowError("ego_missing", "ego %d 不在场景里" % int(ego_id))
    if tm.get_track_pose(int(ego_id), cur) is None:
        raise SceneWindowError("ego_not_visible", "ego %d 在当前帧 %d 不可见"
                               % (int(ego_id), cur))
    history: Dict[int, Dict[int, TrackState]] = {}
    future: Dict[int, Dict[int, TrackState]] = {}
    warnings: List[str] = []
    for tid in ids:
        dims = list(tm.get_track_dimensions(int(tid)) or [2.0, 1.6, 4.5])
        while len(dims) < 3:
            dims.append(4.5)
        frames_have = _track_frames(tm, tid)
        cls = "car"
        try:
            import phase_zones
            cls = phase_zones._class_of(dims)
        except Exception:  # noqa: BLE001
            pass
        for f in hist_frames:
            p = tm.get_track_pose(int(tid), int(f))
            if p is None:
                continue
            history.setdefault(int(tid), {})[int(f)] = TrackState(
                track_id=int(tid), frame=int(f), timestamp=float(f) / fps,
                position=_pos_of(p), velocity=_velocity(tm, tid, f, fps),
                acceleration=_accel(tm, tid, f, fps), yaw=_yaw_of(p),
                dimensions=(float(dims[0]), float(dims[1]), float(dims[2])), cls=cls)
        for f in fut_frames:
            p = tm.get_track_pose(int(tid), int(f))
            if p is None:
                continue
            future.setdefault(int(tid), {})[int(f)] = TrackState(
                track_id=int(tid), frame=int(f), timestamp=float(f) / fps,
                position=_pos_of(p), velocity=_velocity(tm, tid, f, fps),
                acceleration=_accel(tm, tid, f, fps), yaw=_yaw_of(p),
                dimensions=(float(dims[0]), float(dims[1]), float(dims[2])), cls=cls)
        hf = [f for f in hist_frames if f in frames_have]
        if hf and hf[0] > hist_frames[0]:
            warnings.append("track %d 在窗口起点之后才出现（f%d）" % (tid, hf[0]))
        if hf and hf[-1] < cur:
            warnings.append("track %d 在当前帧之前消失（f%d）" % (tid, hf[-1]))
    if not history:
        raise SceneWindowError("empty_window", "窗口内没有有效状态")
    occ = occlusion or OcclusionSpec()
    if occ.gt_masked and not offline_gt_masking:
        raise SceneWindowError("gt_mask_online", "gt_masked 只允许离线评测侧")
    win = SceneWindow(dataset="track_manager", recording_id=int(hash(str(getattr(tm, "scene_path", "")))
                                                               % 100000),
                      fps=fps, ego_id=int(ego_id), start_frame=int(hist_frames[0]),
                      end_frame=cur, future_frames=tuple(fut_frames), history=history,
                      future_ground_truth=future,
                      track_ids=tuple(sorted(set(history) | set(future))),
                      map=map_data if map_data is not None else map_from_track_manager(tm),
                      occlusion=occ, warnings=warnings,
                      provenance={"schema_version": SCHEMA_VERSION, "builder": BUILDER_VERSION,
                                  "dataset": "track_manager",
                                  "scene_path": getattr(tm, "scene_path", None),
                                  "fps": fps, "history_s": history_s,
                                  "future_s": future_s,
                                  "coordinate_frame": COORDINATE_FRAME,
                                  "source": "4dgs_optional"})
    assert_valid(win, require_future=require_future)
    return win
