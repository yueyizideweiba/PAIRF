# -*- coding: utf-8 -*-
"""Argoverse 2 运动预测（AV2-MF）→ 与 `SceneTM` 同接口。

数据来源
--------
官方 S3 桶（匿名可读）：
    s3://argoverse/datasets/av2/motion-forecasting/<split>/<uuid>/scenario_<uuid>.parquet
    同目录下的 log_map_archive_<uuid>.json 是车道几何（本模块先用位姿，地图留待后续）
一个场景 = 一个 parquet，列：
    track_id, object_type, object_category, timestep,
    position_x, position_y, heading, velocity_x, velocity_y,
    scenario_id, focal_track_id, city
`test` 是 50 步（5 s @10 Hz），`train`/`val` 是 110 步（11 s）。

坐标
----
`heading` 是**弧度**、相对 +x 逆时针；本项目 yaw 用 `atan2(fwd_x, fwd_z)`，
所以 `yaw = atan2(cos h, sin h)`（与 `levelx` 同一约定）。
地面系：`world = (position_x, 0, position_y)`。
"""
from __future__ import annotations

import glob
import json
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np

FPS = 10.0
_DIMS = {
    "vehicle": [1.9, 1.6, 4.5],
    "car": [1.9, 1.6, 4.5],
    "truck": [2.4, 3.0, 8.0],
    "bus": [2.5, 3.2, 11.0],
    "pedestrian": [0.6, 1.7, 0.6],
    "riderless_bicycle": [0.7, 1.7, 1.8],
    "cyclist": [0.7, 1.7, 1.8],
    "motorcyclist": [0.8, 1.7, 2.0],
}
_SKIP = {"background", "static", "construction", "cone", "sign", "unknown"}


def _pose(x: float, z: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    m[0, 3], m[2, 3] = float(x), float(z)
    return m


def _tid(x: Any) -> int:
    """track_id 在 parquet 里是字符串（可能带 'AV' 之类前缀），统一成 int。"""
    try:
        return int(float(x))
    except Exception:  # noqa: BLE001
        import re
        d = re.sub(r"\D", "", str(x))
        return int(d) if d else 0


def _yaw_from_heading(h: float) -> float:
    return math.atan2(math.cos(float(h)), math.sin(float(h)))


class ArgoverseScene:
    """与 `LevelXScene`/`SceneTM` 同接口（track_ids / get_track_pose / ...）。"""

    def __init__(self, parquet_path: str, fps: float = FPS):
        import pandas as pd
        self.path = os.path.abspath(parquet_path)
        self.fps = float(fps)
        df = pd.read_parquet(self.path)
        self.scenario_id = str(df["scenario_id"].iloc[0]) if "scenario_id" in df else ""
        self.focal_track_id = (_tid(df["focal_track_id"].iloc[0])
                               if "focal_track_id" in df else -1)
        self.city = str(df["city"].iloc[0]) if "city" in df else ""
        self.synthetic_tracks: Dict[int, Dict[str, Any]] = {}
        self.track_to_frames: Dict[int, Dict[int, int]] = {}
        for tid, grp in df.groupby("track_id"):
            cls = str(grp["object_type"].iloc[0]).lower()
            if cls in _SKIP:
                continue
            dims = list(_DIMS.get(cls, [1.6, 1.5, 3.5]))
            poses: Dict[int, np.ndarray] = {}
            for _, row in grp.iterrows():
                try:
                    poses[int(row["timestep"])] = _pose(float(row["position_x"]),
                                                        float(row["position_y"]),
                                                        _yaw_from_heading(float(row["heading"])))
                except Exception:  # noqa: BLE001
                    continue
            if len(poses) < 2:
                continue
            tid_i = _tid(tid)
            self.synthetic_tracks[tid_i] = {"poses": poses, "dims": dims, "type": cls,
                                            "ego": tid_i == self.focal_track_id}
            self.track_to_frames[tid_i] = {f: tid_i for f in poses}
        allf = [f for t in self.synthetic_tracks.values() for f in t["poses"]]
        self.num_frames = (max(allf) + 1) if allf else 0

    # ---- SceneTM 兼容接口
    def track_ids(self) -> List[int]:
        return sorted(self.synthetic_tracks)

    def is_synthetic(self, tid: int) -> bool:
        return True

    def get_track_pose(self, tid: int, f: int):
        spec = self.synthetic_tracks.get(int(tid))
        return None if not spec else spec["poses"].get(int(f))

    def get_track_dimensions(self, tid: int) -> List[float]:
        spec = self.synthetic_tracks.get(int(tid))
        return list(spec["dims"]) if spec else [1.9, 1.6, 4.5]

    def class_of(self, tid: int) -> str:
        spec = self.synthetic_tracks.get(int(tid))
        return str((spec or {}).get("type") or "vehicle")

    def prewarm_collision_shapes(self, ids=None) -> None:
        return None

    def set_synthetic_pose(self, tid: int, f: int, pose) -> None:
        spec = self.synthetic_tracks.get(int(tid))
        if spec is not None:
            spec["poses"][int(f)] = np.asarray(pose, dtype=np.float64)


def list_scenarios(root: str) -> List[str]:
    """列出 raw 目录里所有 scenario parquet。"""
    return sorted(glob.glob(os.path.join(root, "*scenario_*.parquet")))


def load_map(json_path: str) -> Dict[str, Any]:
    """读 log_map_archive：车道中心线（世界坐标折线），供后续车道级分析。"""
    with open(json_path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    lanes = []
    for lm in d.get("lane_segments", d.get("lane_segments", [])) or []:
        pts = []
        for key in ("centerline", "left_lane_boundary", "right_lane_boundary"):
            pass
        cl = lm.get("centerline") or {}
        pts = cl.get("point_list") or lm.get("polyline") or []
        if pts:
            lanes.append({"id": lm.get("id"), "points": [(float(p["x"]), float(p["y"])) for p in pts]})
    return {"lanes": lanes, "raw_keys": sorted(d.keys())}
