# -*- coding: utf-8 -*-
"""统一数据契约（Stage 1）：`SceneWindow` 与它的组件。

设计目标
--------
四数据集（highD / inD / rounD / exiD）与 4DGS/TrackManager 场景都产出**同一个** schema，
下游（预测、求解、评测）只认这个 schema，不再各自读 CSV。

三条硬约束
----------
1. **坐标只有一个约定**：`position` 是世界 `(x, z)` 米，右-handed 的地面平面，y 向上。
   内部 BEV 若按 `(x, y)` 处理，必须显式调用 `world_to_bev` / `bev_to_world`，
   不允许在字段里混用。
2. **history 与 future_ground_truth 物理分开**：`SceneWindow.online_context()` 返回的对象
   **不包含**任何未来字段，预测/求解只能拿到它。未来真值只在离线评测侧存在。
3. **缺帧就是无效帧**：`valid_mask` 逐帧标注，缺帧不补零轨迹；短轨迹/中途出现/消失
   都通过 mask + `observed_frames` 表达，不伪造运动。

版本：`scene-window/1.0.0`。改字段必须升版本，并在 `provenance` 里记录。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "scene-window/1.0.0"
COORDINATE_FRAME = "world_xz"          # position=(x,z)，米，y 向上
MAP_UNAVAILABLE = "unavailable"
MAP_AVAILABLE = "available"


class SceneWindowError(ValueError):
    """窗口不可用：带原因码，调用方据此返回明确错误而不是空轨迹。"""

    def __init__(self, code: str, message: str, detail: Optional[Dict[str, Any]] = None):
        self.code = code
        self.detail = detail or {}
        super().__init__("[%s] %s" % (code, message))


# --------------------------------------------------------------------------- 坐标
def world_to_bev(x: float, z: float) -> Tuple[float, float]:
    """世界 (x,z) → BEV (x,y)。只此一处允许做这个映射。"""
    return float(x), float(z)


def bev_to_world(x: float, y: float) -> Tuple[float, float]:
    """BEV (x,y) → 世界 (x,z)。"""
    return float(x), float(y)


def yaw_from_velocity(vx: float, vz: float, default: float = 0.0) -> float:
    """由速度方向求 yaw（与本仓库约定一致：前向 = (sin yaw, cos yaw)）。"""
    if math.hypot(vx, vz) < 1e-6:
        return float(default)
    return math.atan2(float(vx), float(vz))


def heading_to_yaw(heading: float) -> float:
    """heading（弧度，数学系 atan2(dy,dx)）→ 本仓库 yaw。

    数据集里的 heading 是 `atan2(dy, dx)`；本仓库 yaw 是 `atan2(fwd_x, fwd_z)`。
    两者换算：yaw = atan2(cos(h), sin(h))，与 `levelx._yaw_from_heading` 同义。
    """
    return math.atan2(math.cos(float(heading)), math.sin(float(heading)))


def obb_corners(position: Sequence[float], yaw: float, dims: Sequence[float],
                inset: float = 0.0) -> List[Tuple[float, float]]:
    """OBB 四角（世界 x,z），顺序：左前/右前/右后/左后。

    `dims = [W, H, L]`（宽、高、长），长沿 yaw 前向。`inset` 为内缩量（米），
    用于可视化或接触检测余量；不改变尺寸语义。
    """
    w = max(1e-6, float(dims[0]) - 2.0 * inset)
    ln = max(1e-6, float(dims[-1]) - 2.0 * inset)
    hw, hl = 0.5 * w, 0.5 * ln
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    # 局部 (left, forward) → 世界：forward=(s,c)，left=(c,-s)
    out = []
    for left, fwd in ((hw, hl), (-hw, hl), (-hw, -hl), (hw, -hl)):
        out.append((float(position[0]) + left * c + fwd * s,
                    float(position[1]) - left * s + fwd * c))
    return out


# --------------------------------------------------------------------------- 契约对象
@dataclass
class DatasetSpec:
    dataset: str
    data_dir: str
    fps_default: float = 25.0
    legacy_highd: bool = False
    tracks_suffix: str = "tracks.csv"
    meta_suffix: str = "tracksMeta.csv"
    recording_meta_suffix: str = "recordingMeta.csv"
    coordinate_frame: str = COORDINATE_FRAME
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {"dataset": self.dataset, "data_dir": self.data_dir,
                "fps_default": self.fps_default, "legacy_highd": self.legacy_highd,
                "coordinate_frame": self.coordinate_frame,
                "schema_version": self.schema_version}


@dataclass
class RecordingInfo:
    dataset: str
    recording_id: int
    data_dir: str
    fps: Optional[float] = None
    num_frames: int = 0
    track_count: int = 0
    files: Dict[str, Optional[str]] = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)
    status: str = "ok"                    # ok | degraded | unavailable
    reasons: List[str] = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"dataset": self.dataset, "recording_id": self.recording_id,
                "data_dir": self.data_dir, "fps": self.fps,
                "num_frames": self.num_frames, "track_count": self.track_count,
                "files": self.files, "missing": self.missing, "status": self.status,
                "reasons": self.reasons, "provenance": self.provenance}


@dataclass
class TrackState:
    track_id: int
    frame: int
    timestamp: float
    position: Tuple[float, float]      # world (x, z)
    velocity: Tuple[float, float]      # world (vx, vz)
    acceleration: Tuple[float, float]
    yaw: float
    dimensions: Tuple[float, float, float]   # [W, H, L]
    cls: str = "car"
    lane_id: Optional[str] = None             # highD.laneId / exiD.laneletId（可选）
    valid: bool = True
    coordinate_frame: str = COORDINATE_FRAME

    def to_dict(self) -> Dict[str, Any]:
        return {"track_id": int(self.track_id), "frame": int(self.frame),
                "timestamp": round(float(self.timestamp), 6),
                "position": [round(float(v), 6) for v in self.position],
                "velocity": [round(float(v), 6) for v in self.velocity],
                "acceleration": [round(float(v), 6) for v in self.acceleration],
                "yaw": round(float(self.yaw), 6),
                "dimensions": [round(float(v), 4) for v in self.dimensions],
                "class": str(self.cls), "lane_id": self.lane_id,
                "valid": bool(self.valid),
                "coordinate_frame": self.coordinate_frame}


@dataclass
class TrackTrajectory:
    track_id: int
    states: Dict[int, TrackState] = field(default_factory=dict)
    cls: str = "car"
    dimensions: Tuple[float, float, float] = (2.0, 1.6, 4.5)
    provenance: Dict[str, Any] = field(default_factory=dict)

    def ordered_frames(self) -> List[int]:
        return sorted(self.states)

    def state_at(self, frame: int) -> Optional[TrackState]:
        return self.states.get(int(frame))

    def valid_mask(self, frames: Sequence[int]) -> List[bool]:
        return [int(f) in self.states for f in frames]

    def to_dict(self, frames: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        fr = list(frames) if frames is not None else self.ordered_frames()
        return {"track_id": int(self.track_id), "class": self.cls,
                "dimensions": [round(float(v), 4) for v in self.dimensions],
                "frames": [int(f) for f in fr],
                "valid_mask": self.valid_mask(fr),
                "states": [self.states[int(f)].to_dict() for f in fr if int(f) in self.states],
                "provenance": self.provenance}


@dataclass
class MapData:
    status: str = MAP_UNAVAILABLE
    source: Optional[str] = None
    lanes: List[Dict[str, Any]] = field(default_factory=list)
    note: str = "该数据集无车道级地图，不编造车道"

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "source": self.source,
                "n_lanes": len(self.lanes), "lanes": self.lanes[:200], "note": self.note}


@dataclass
class OcclusionSpec:
    status: str = "none"                   # none | explicit | first_visible | gt_masked
    source: Optional[str] = None
    first_visible: Dict[int, int] = field(default_factory=dict)
    geometry: List[Dict[str, Any]] = field(default_factory=list)
    gt_masked: bool = False                # True 仅允许出现在离线评测侧
    note: str = ""

    def visible(self, track_id: int, frame: int) -> bool:
        if self.status in ("none", "explicit"):
            return True
        fv = self.first_visible.get(int(track_id))
        return True if fv is None else int(frame) >= int(fv)

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "source": self.source,
                "first_visible": {str(k): int(v) for k, v in self.first_visible.items()},
                "n_geometry": len(self.geometry), "gt_masked": bool(self.gt_masked),
                "note": self.note}


@dataclass
class OnlineContext:
    """**在线**可见的一切：只有历史 + 当前帧。禁止出现任何未来字段。"""

    dataset: str
    recording_id: int
    fps: float
    ego_id: int
    frame: int                          # 当前帧
    history_frames: Tuple[int, ...]
    tracks: Dict[int, Dict[int, TrackState]]   # track_id -> frame -> state（仅 ≤ 当前帧）
    track_ids: Tuple[int, ...]
    map: MapData
    occlusion: OcclusionSpec
    provenance: Dict[str, Any]
    schema_version: str = SCHEMA_VERSION
    coordinate_frame: str = COORDINATE_FRAME

    def to_dict(self) -> Dict[str, Any]:
        return {"dataset": self.dataset, "recording_id": int(self.recording_id),
                "fps": float(self.fps), "ego_id": int(self.ego_id), "frame": int(self.frame),
                "history_frames": [int(f) for f in self.history_frames],
                "track_ids": [int(t) for t in self.track_ids],
                "tracks": {str(t): [s.to_dict() for _, s in sorted(tr.items())]
                           for t, tr in self.tracks.items()},
                "map": self.map.to_dict(), "occlusion": self.occlusion.to_dict(),
                "provenance": self.provenance, "schema_version": self.schema_version,
                "coordinate_frame": self.coordinate_frame}


@dataclass
class SceneWindow:
    dataset: str
    recording_id: int
    fps: float
    ego_id: int
    start_frame: int
    end_frame: int                      # = 当前帧
    future_frames: Tuple[int, ...]
    history: Dict[int, Dict[int, TrackState]]
    future_ground_truth: Dict[int, Dict[int, TrackState]]
    track_ids: Tuple[int, ...]
    map: MapData = field(default_factory=MapData)
    occlusion: OcclusionSpec = field(default_factory=OcclusionSpec)
    provenance: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION
    coordinate_frame: str = COORDINATE_FRAME

    # ---- 在线视图 ----
    def online_context(self) -> OnlineContext:
        """预测/求解唯一允许拿到的对象：**不含 future_ground_truth**。"""
        return OnlineContext(
            dataset=self.dataset, recording_id=self.recording_id, fps=self.fps,
            ego_id=self.ego_id, frame=self.end_frame,
            history_frames=tuple(sorted({f for tr in self.history.values() for f in tr})),
            tracks={int(t): dict(tr) for t, tr in self.history.items()},
            track_ids=tuple(int(t) for t in self.track_ids),
            map=self.map, occlusion=self.occlusion, provenance=dict(self.provenance))

    def frames(self) -> Tuple[int, ...]:
        return tuple(range(int(self.start_frame), int(self.end_frame) + 1))

    def trajectory(self, track_id: int) -> TrackTrajectory:
        t = int(track_id)
        st = dict(self.history.get(t) or {})
        st.update(self.future_ground_truth.get(t) or {})
        if not st:
            raise SceneWindowError("track_absent", "轨迹 %d 不在窗口内" % t,
                                   {"track_id": t})
        first = st[min(st)]
        return TrackTrajectory(track_id=t, states=st, cls=first.cls,
                               dimensions=first.dimensions,
                               provenance={"dataset": self.dataset,
                                           "recording_id": int(self.recording_id)})

    def summary(self) -> Dict[str, Any]:
        obs = {int(t): len(tr) for t, tr in self.history.items()}
        return {"schema_version": self.schema_version, "dataset": self.dataset,
                "recording_id": int(self.recording_id), "fps": float(self.fps),
                "ego_id": int(self.ego_id), "start_frame": int(self.start_frame),
                "current_frame": int(self.end_frame),
                "history_frames": len(self.online_context().history_frames),
                "future_frames": len(self.future_frames),
                "tracks": len(self.track_ids),
                "observed_states_history": obs,
                "observed_states_future": {int(t): len(tr)
                                           for t, tr in self.future_ground_truth.items()},
                "map_status": self.map.status, "occlusion_status": self.occlusion.status,
                "warnings": list(self.warnings), "provenance": self.provenance}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema_version": self.schema_version,
                "coordinate_frame": self.coordinate_frame,
                "dataset": self.dataset, "recording_id": int(self.recording_id),
                "fps": float(self.fps), "ego_id": int(self.ego_id),
                "start_frame": int(self.start_frame), "current_frame": int(self.end_frame),
                "future_frames": [int(f) for f in self.future_frames],
                "track_ids": [int(t) for t in self.track_ids],
                "history": {str(t): {str(f): s.to_dict() for f, s in sorted(tr.items())}
                            for t, tr in self.history.items()},
                "future_ground_truth": {str(t): {str(f): s.to_dict()
                                                 for f, s in sorted(tr.items())}
                                        for t, tr in self.future_ground_truth.items()},
                "map": self.map.to_dict(), "occlusion": self.occlusion.to_dict(),
                "provenance": self.provenance, "warnings": list(self.warnings)}


# --------------------------------------------------------------------------- 校验
def validate_window(win: SceneWindow, require_future: bool = True,
                    min_future_frames: int = 1) -> List[str]:
    """返回问题列表（空 = 合法）。问题分 error / warning 两类，见返回值前缀。"""
    errs: List[str] = []
    if win.schema_version != SCHEMA_VERSION:
        errs.append("error: schema_version 必须为 %s（实际 %r）"
                    % (SCHEMA_VERSION, win.schema_version))
    if win.coordinate_frame != COORDINATE_FRAME:
        errs.append("error: coordinate_frame 必须为 %s" % COORDINATE_FRAME)
    if win.end_frame < win.start_frame:
        errs.append("error: end_frame < start_frame")
    if int(win.ego_id) not in set(int(t) for t in win.track_ids):
        errs.append("error: ego %d 不在窗口轨迹里" % int(win.ego_id))
    hist = win.history.get(int(win.ego_id)) or {}
    if int(win.end_frame) not in hist:
        errs.append("error: ego 在当前帧 %d 不可见（valid_mask=False），不能作为预测主体"
                    % int(win.end_frame))
    if require_future:
        if not win.future_frames:
            errs.append("error: future_frames 为空（horizon 不足）")
        ego_fut = win.future_ground_truth.get(int(win.ego_id)) or {}
        got = sum(1 for f in win.future_frames if int(f) in ego_fut)
        if got < max(1, int(min_future_frames)):
            errs.append("error: ego 未来真值只有 %d 帧（要求 ≥ %d），不能做离线评测"
                        % (got, max(1, int(min_future_frames))))
    # 警告：轨迹中途出现/消失
    for t, tr in win.history.items():
        frames = sorted(tr)
        if frames and frames[0] > win.start_frame:
            errs.append("warning: track %d 在窗口起点之后才出现（首帧 %d）" % (t, frames[0]))
        if frames and frames[-1] < win.end_frame:
            errs.append("warning: track %d 在当前帧之前消失（末帧 %d）" % (t, frames[-1]))
    if win.map.status not in (MAP_AVAILABLE, MAP_UNAVAILABLE):
        errs.append("error: map.status 非法：%r" % win.map.status)
    if win.occlusion.gt_masked:
        errs.append("warning: occlusion.gt_masked=True —— 只允许出现在离线评测侧")
    return errs


def assert_valid(win: SceneWindow, require_future: bool = True) -> None:
    errs = [e for e in validate_window(win, require_future=require_future)
            if e.startswith("error:")]
    if errs:
        raise SceneWindowError("invalid_window", "; ".join(errs)[:500],
                               {"issues": errs})
