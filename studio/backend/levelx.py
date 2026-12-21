# -*- coding: utf-8 -*-
"""levelXdata 数据集加载器（highD / inD / rounD / exiD）→ 与 `SceneTM` 同接口。

为什么需要它
------------
四篇参考论文用的正是这四个数据集（DRIFT: rounD/inD/exiD；RiskNet: highD/inD/rounD），
而本项目此前只有 Waymo。要做**同数据集的横向比较**，必须先把它们读成同一套接口。

两种格式
--------
* **highD**（旧格式）：`frame,id,x,y,width,height,xVelocity,yVelocity,...`（**没有 heading**，
  由速度方向导出）；
* **inD / rounD / exiD**：`xCenter,yCenter,heading,width,length,...`（有 heading 与长度）。

坐标映射
--------
数据集的地面系 (x, y)，其中 **y 沿道路纵向**；本项目的地面系是 (x, z)（z 向前）。
所以 `world = (x_dataset, 0, y_dataset)`。
`heading` 在数据集中是 `atan2(dy, dx)`；本项目 yaw 用 `atan2(fwd_x, fwd_z)`，
两者换算：`yaw = atan2(cos(heading), sin(heading))`（由下方 `_yaw_from_heading` 实现，
并用速度方向做过一致性校验）。
"""
from __future__ import annotations

import csv
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

FPS_DEFAULT = 25.0
H_CAR_M = 1.6
H_TRUCK_M = 3.2
H_VRU_M = 1.7
_STYLE = {"highD": "legacy", "inD": "levelx", "rounD": "levelx", "exiD": "levelx"}


def _pose(x: float, z: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    m[0, 3], m[2, 3] = float(x), float(z)
    return m


def _yaw_from_v(vx: float, vz: float) -> float:
    """速度方向 → 本项目 yaw（atan2(fwd_x, fwd_z)）。"""
    if abs(vx) < 1e-6 and abs(vz) < 1e-6:
        return 0.0
    return math.atan2(float(vx), float(vz))


def _yaw_from_heading(heading: float) -> float:
    """数据集 heading（atan2(dy, dx)）→ 本项目 yaw（atan2(fwd_x, fwd_z)）。"""
    return math.atan2(math.cos(float(heading)), math.sin(float(heading)))


def _dim_from_class(cls: str, width: float, length: float) -> List[float]:
    c = str(cls or "").lower()
    h = H_TRUCK_M if ("truck" in c or "bus" in c or "trailer" in c) else (
        H_VRU_M if ("ped" in c or "bike" in c or "motor" in c) else H_CAR_M)
    return [float(width), float(h), float(length)]


class LevelXScene:
    """一个 recording 的轨迹（与 SceneTM 同接口：track_ids / get_track_pose / ...）。"""

    def __init__(self, data_dir: str, recording_id: int = 0,
                 max_frames: Optional[int] = None, fps: Optional[float] = None):
        self.data_dir = os.path.abspath(data_dir)
        self.recording_id = int(recording_id)
        self.synthetic_tracks: Dict[int, Dict[str, Any]] = {}
        self.track_to_frames: Dict[int, Dict[int, int]] = {}
        meta = self._read_meta()
        self.is_legacy = bool(meta.get("_legacy"))
        self.fps = float(fps or meta.get("fps") or FPS_DEFAULT)
        self._class = meta.get("class") or {}
        self._load_tracks(max_frames=max_frames)
        all_frames = [f for t in self.synthetic_tracks.values() for f in t["poses"]]
        self.num_frames = (max(all_frames) + 1) if all_frames else 0

    # ---- 元信息
    def _read_meta(self) -> Dict[str, Any]:
        d = self.data_dir
        rid = self.recording_id
        out: Dict[str, Any] = {}
        rec = self._pick(d, rid, "recordingMeta.csv")
        if rec:
            with open(rec, newline="") as fh:
                for row in csv.DictReader(fh):
                    if int(float(row.get("recordingId", 0))) == rid:
                        out["fps"] = float(row.get("frameRate") or FPS_DEFAULT)
                        break
        tm = self._pick(d, rid, "tracksMeta.csv")
        cls: Dict[int, str] = {}
        if tm:
            with open(tm, newline="") as fh:
                for row in csv.DictReader(fh):
                    try:
                        if int(float(row.get("recordingId", rid))) == rid:
                            cls[int(float(row["trackId"]))] = str(row.get("class") or "")
                    except Exception:  # noqa: BLE001
                        continue
        out["class"] = cls
        out["_legacy"] = self._is_legacy(self._pick(d, rid, "tracks.csv"))
        return out

    @staticmethod
    def _pick(d: str, rid: int, suffix: str) -> Optional[str]:
        cand = os.path.join(d, "%02d_%s" % (rid, suffix))
        if os.path.exists(cand):
            return cand
        # highD 用 01_ / exiD 可能用 0_ 前缀
        for name in os.listdir(d) if os.path.isdir(d) else []:
            if name.endswith(suffix) and name.split("_")[0].isdigit():
                if int(name.split("_")[0]) == rid:
                    return os.path.join(d, name)
        return None

    @staticmethod
    def _is_legacy(path: Optional[str]) -> bool:
        if not path:
            return False
        try:
            with open(path, newline="") as fh:
                head = fh.readline()
            return ("id" in head.split(",")) and ("xCenter" not in head)
        except Exception:  # noqa: BLE001
            return False

    # ---- 轨迹
    def _load_tracks(self, max_frames: Optional[int] = None) -> None:
        path = self._pick(self.data_dir, self.recording_id, "tracks.csv")
        if not path:
            raise FileNotFoundError("找不到 tracks.csv：%s (rec %d)"
                                    % (self.data_dir, self.recording_id))
        with open(path, newline="") as fh:
            rd = csv.DictReader(fh)
            cols = set(rd.fieldnames or [])
            legacy = self.is_legacy or ("xCenter" not in cols)
            for row in rd:
                try:
                    rid = int(float(row.get("recordingId", self.recording_id)))
                    if rid != self.recording_id:
                        continue
                    tid = int(float(row.get("id") if legacy else row.get("trackId")))
                    f = int(float(row["frame"]))
                    if max_frames is not None and f >= int(max_frames):
                        continue
                    if legacy:
                        x = float(row["x"]); z = float(row["y"])
                        w = float(row.get("width") or 2.0)
                        ln = float(row.get("height") or 4.5)   # highD 的 height 即车长
                        vx = float(row.get("xVelocity") or 0.0)
                        vz = float(row.get("yVelocity") or 0.0)
                        yaw = _yaw_from_v(vx, vz)
                        cls = self._class.get(tid, "car")
                    else:
                        x = float(row["xCenter"]); z = float(row["yCenter"])
                        w = float(row.get("width") or 2.0)
                        ln = float(row.get("length") or 4.5)
                        vx = float(row.get("xVelocity") or 0.0)
                        vz = float(row.get("yVelocity") or 0.0)
                        # **优先用速度方向**：heading 的**单位在不同版本/数据集里不一致**
                        # （实测 inD 是 0–360 **度**，而格式文档写的是弧度；我第一版直接
                        #  math.degrees(heading) 又乘了一次，导致朝向差 57°）。
                        # 速度方向没有单位歧义，静止时才退回 heading（按数值范围判单位）。
                        if math.hypot(vx, vz) > 0.5:
                            yaw = _yaw_from_v(vx, vz)
                        else:
                            hd = float(row.get("heading") or 0.0)
                            hd_rad = math.radians(hd) if abs(hd) > 6.5 else hd
                            yaw = _yaw_from_heading(hd_rad)
                        cls = self._class.get(tid, row.get("class") or "car")
                except Exception:  # noqa: BLE001
                    continue
                spec = self.synthetic_tracks.setdefault(tid, {
                    "poses": {}, "dims": _dim_from_class(cls, w, ln), "type": cls,
                    "ego": False})
                spec["poses"][f] = _pose(x, z, yaw)
                self.track_to_frames.setdefault(tid, {})[f] = tid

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
        return list(spec["dims"]) if spec else [2.0, 1.6, 4.5]

    def class_of(self, tid: int) -> str:
        spec = self.synthetic_tracks.get(int(tid))
        return str((spec or {}).get("type") or "car")

    def prewarm_collision_shapes(self, ids=None) -> None:
        return None

    def set_synthetic_pose(self, tid: int, f: int, pose) -> None:
        spec = self.synthetic_tracks.get(int(tid))
        if spec is not None:
            spec["poses"][int(f)] = np.asarray(pose, dtype=np.float64)


def list_recordings(data_dir: str) -> List[int]:
    """列出该数据集目录里有哪些 recording 编号。"""
    out = set()
    for name in os.listdir(data_dir):
        if not name.endswith("_tracks.csv"):
            continue
        pre = name.split("_")[0]
        if pre.isdigit():
            out.add(int(pre))
    return sorted(out)


def auto_scene(path: str, **kwargs) -> LevelXScene:
    """从路径猜 recording：给到 `.../data` 目录时取 00；给到具体 csv 时按其前缀。"""
    p = os.path.abspath(path)
    rec = kwargs.pop("recording_id", None)
    if os.path.isfile(p):
        base = os.path.basename(p)
        rec = int(base.split("_")[0]) if rec is None else rec
        p = os.path.dirname(p)
    if rec is None:
        names = list_recordings(p)
        rec = names[0] if names else 0
    return LevelXScene(p, recording_id=int(rec), **kwargs)
