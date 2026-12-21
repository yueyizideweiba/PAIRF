# -*- coding: utf-8 -*-
"""LevelX 2D 轨迹级参数化编辑（01 的"参数化编辑"，不依赖 4DGS）。

只改在线上下文里的轨迹（历史帧），不改地图/不重建场景：
  * `delete`  ：删掉参与者；
  * `speed`   ：从某帧起按倍率缩放位移/速度（加速/减速前车）；
  * `lateral` ：从某帧起整体横移（贴近/远离车道中心，制造加塞空间）；
  * `inject`  ：插入一条给定轨迹的参与者（可用来做"加塞车"）。

约定：编辑是**纯函数**（返回新的 OnlineContext/SceneWindow，入参不变），
且只允许改 `frame ≤ now` 的历史；未来真值只在 SceneWindow 编辑时同步改，
避免把编辑后的历史与未编辑的未来拼在一起。
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .scene_contract import OnlineContext, SceneWindow, TrackState

EDIT_SCHEMA = "levelx-track-edit/1.0.0"


def _fps_of(ctx_or_win) -> float:
    return float(getattr(ctx_or_win, "fps", 10.0) or 10.0)


def _yaw_from_motion(p0: Sequence[float], p1: Sequence[float], default: float = 0.0) -> float:
    dx = float(p1[0]) - float(p0[0])
    dz = float(p1[1]) - float(p0[1])
    if math.hypot(dx, dz) < 1e-9:
        return float(default)
    return math.atan2(dx, dz)


def validate_spec(spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """把编辑 spec 归一化并检查字段（未知字段直接报错，避免拼错静默失效）。"""
    spec = dict(spec or {})
    known = {"delete", "speed", "lateral", "inject", "note"}
    unknown = [k for k in spec if k not in known]
    if unknown:
        raise ValueError("未知编辑字段：%s" % unknown)
    out = {"delete": [int(x) for x in (spec.get("delete") or [])],
           "speed": [], "lateral": [], "inject": [], "note": spec.get("note")}
    for e in spec.get("speed") or []:
        factor = float(e["factor"])
        if factor <= 0:
            raise ValueError("speed.factor 必须 > 0")
        out["speed"].append({"id": int(e["id"]), "factor": factor,
                             "start_frame": (None if e.get("start_frame") is None
                                             else int(e["start_frame"]))})
    for e in spec.get("lateral") or []:
        out["lateral"].append({"id": int(e["id"]), "offset_m": float(e["offset_m"]),
                               "start_frame": (None if e.get("start_frame") is None
                                               else int(e["start_frame"]))})
    for e in spec.get("inject") or []:
        xy = [[float(p[0]), float(p[1])] for p in (e.get("xy") or [])]
        if len(xy) < 2:
            raise ValueError("inject.xy 至少 2 个点")
        frames = e.get("frames") or list(range(len(xy)))
        if len(frames) != len(xy):
            raise ValueError("inject.frames 与 xy 长度必须一致")
        out["inject"].append({"track_id": int(e["track_id"]),
                              "frames": [int(x) for x in frames], "xy": xy,
                              "dims": [float(x) for x in (e.get("dims") or [2.0, 1.6, 4.5])],
                              "cls": str(e.get("cls") or "vehicle"),
                              "lane_id": e.get("lane_id")})
    return out


def _first_frame(tr: Dict[int, TrackState]) -> int:
    return min(tr) if tr else 0


def apply_to_tracks(tracks: Dict[int, Dict[int, TrackState]], spec: Dict[str, Any],
                    fps: float) -> Dict[int, Dict[int, TrackState]]:
    """对 `{tid: {frame: TrackState}}` 应用编辑，返回新的字典（不改入参）。"""
    spec = validate_spec(spec)
    out: Dict[int, Dict[int, TrackState]] = {int(t): dict(tr) for t, tr in tracks.items()}
    for tid in spec["delete"]:
        out.pop(int(tid), None)
    for e in spec["speed"]:
        tr = out.get(int(e["id"]))
        if not tr:
            continue
        f0 = e["start_frame"] if e["start_frame"] is not None else _first_frame(tr)
        factor = float(e["factor"])
        prev_orig = None      # 原始上一帧位置（不能拿已编辑过的位置做差分）
        prev_new = None       # 编辑后的上一帧位置
        for f in sorted(tr):
            st = tr[f]            # 注意：st 读的是原始 TrackState 的副本
            if f < f0:
                prev_orig = (st.position[0], st.position[1])
                prev_new = prev_orig
                continue
            if prev_orig is None:
                newp = (st.position[0], st.position[1])
            else:
                newp = (prev_new[0] + (st.position[0] - prev_orig[0]) * factor,
                        prev_new[1] + (st.position[1] - prev_orig[1]) * factor)
            tr[f] = dataclasses.replace(
                st, position=newp,
                velocity=(st.velocity[0] * factor, st.velocity[1] * factor),
                acceleration=(st.acceleration[0] * factor,
                              st.acceleration[1] * factor))
            prev_orig = (st.position[0], st.position[1])
            prev_new = newp
    for e in spec["lateral"]:
        tr = out.get(int(e["id"]))
        if not tr:
            continue
        f0 = e["start_frame"] if e["start_frame"] is not None else _first_frame(tr)
        off = float(e["offset_m"])
        for f in sorted(tr):
            if f < f0:
                continue
            st = tr[f]
            left = (math.cos(st.yaw), -math.sin(st.yaw))
            tr[f] = dataclasses.replace(
                st, position=(st.position[0] + off * left[0],
                              st.position[1] + off * left[1]))
    for e in spec["inject"]:
        tid = int(e["track_id"])
        if tid in out:
            raise ValueError("inject 的 track_id %d 已存在" % tid)
        frames, xy = e["frames"], e["xy"]
        tr = {}
        for i, f in enumerate(frames):
            j = max(0, i - 1)
            yaw = _yaw_from_motion(xy[j], xy[i], 0.0) if i > 0 else (
                _yaw_from_motion(xy[0], xy[min(1, len(xy) - 1)], 0.0))
            vx = (xy[i][0] - xy[j][0]) * fps if i > 0 else 0.0
            vz = (xy[i][1] - xy[j][1]) * fps if i > 0 else 0.0
            tr[int(f)] = TrackState(track_id=tid, frame=int(f), timestamp=float(f) / fps,
                                    position=(float(xy[i][0]), float(xy[i][1])),
                                    velocity=(vx, vz), acceleration=(0.0, 0.0),
                                    yaw=float(yaw),
                                    dimensions=(e["dims"][0], e["dims"][1], e["dims"][2]),
                                    cls=e["cls"], lane_id=e.get("lane_id"))
        out[tid] = tr
    return out


def apply_to_context(ctx: OnlineContext, spec: Dict[str, Any]) -> OnlineContext:
    tracks = apply_to_tracks(ctx.tracks, spec, _fps_of(ctx))
    return dataclasses.replace(ctx, tracks=tracks, track_ids=tuple(sorted(tracks)))


def apply_to_window(win: SceneWindow, spec: Dict[str, Any]) -> SceneWindow:
    """同时编辑历史与未来真值，保证"编辑过的历史 + 未编辑的未来"不会混在一起。"""
    fps = _fps_of(win)
    hist = apply_to_tracks(win.history, spec, fps)
    fut = apply_to_tracks(win.future_ground_truth, spec, fps)
    return dataclasses.replace(win, history=hist, future_ground_truth=fut,
                               track_ids=tuple(sorted(hist)))


def summarize(before: OnlineContext, after: OnlineContext) -> Dict[str, Any]:
    """编辑前后对比：参与者数量与 ego 到各车的最小距离变化。"""
    def _ego(ctx):
        return (ctx.tracks.get(int(ctx.ego_id)) or {}).get(int(ctx.frame))

    e0, e1 = _ego(before), _ego(after)
    gaps0, gaps1 = [], []
    for tid, tr in before.tracks.items():
        if int(tid) == int(before.ego_id) or e0 is None:
            continue
        st = tr.get(int(before.frame))
        if st is not None:
            gaps0.append(math.hypot(st.position[0] - e0.position[0],
                                    st.position[1] - e0.position[1]))
    for tid, tr in after.tracks.items():
        if int(tid) == int(after.ego_id) or e1 is None:
            continue
        st = tr.get(int(after.frame))
        if st is not None:
            gaps1.append(math.hypot(st.position[0] - e1.position[0],
                                    st.position[1] - e1.position[1]))
    return {"schema_version": EDIT_SCHEMA,
            "n_tracks_before": len(before.tracks), "n_tracks_after": len(after.tracks),
            "min_gap_before_m": (round(min(gaps0), 3) if gaps0 else None),
            "min_gap_after_m": (round(min(gaps1), 3) if gaps1 else None),
            "ego_id": int(before.ego_id), "frame": int(before.frame)}
