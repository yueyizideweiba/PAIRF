# -*- coding: utf-8 -*-
"""LevelX（highD / inD / rounD / exiD）→ 统一 SceneWindow 适配器。

与 `levelx.py` 统一原始几何解释：
  * highD 旧格式：`frame,id,x,y,width(实为车长),height(车宽),xVelocity,yVelocity`
  * inD/rounD/exiD：`frame,trackId,xCenter,yCenter,heading,width,length,...`
  * 世界映射：`world = (x_dataset, 0, y_dataset)`；本契约 `position=(x,z)`
  * 朝向：优先使用录像记录的车身 heading，缺测时才由速度估计
  * 尺寸：`[W, H_class, L]`，H 由类别给（与 `levelx._dim_from_class` 同一张表）

与 `levelx.LevelXScene` 的分工：它保留为"判据可直接吃的 TrackManager 替身"，
本适配器负责**逐帧状态 + valid_mask + history/future 分离**，两者共用类别与代理尺寸规则。
"""
from __future__ import annotations

import csv
import math
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import levelx
from . import dataset_registry as reg
from .scene_contract import (COORDINATE_FRAME, SCHEMA_VERSION, MapData, OcclusionSpec,
                             SceneWindow, SceneWindowError, TrackState, TrackTrajectory,
                             assert_valid, heading_to_yaw, yaw_from_velocity)

BUILDER_VERSION = "levelx-adapter/1.1.0"


def _parse_float(row: Dict[str, str], key: str, default: Optional[float] = None
                 ) -> Optional[float]:
    v = row.get(key)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except Exception:  # noqa: BLE001
        return default


_REC_CACHE: Dict[tuple, Dict[str, Any]] = {}
_REC_LOCK = threading.Lock()


def read_recording(dataset: str, data_dir: str, recording_id: int,
                   max_frames: Optional[int] = None) -> Dict[str, Any]:
    """读一个 recording（带只读缓存）。

    同一 recording 在训练/评测里会被反复读（每个窗口一次 build_window），
    不缓存时 33 个 recording × 8 窗口要重读 264 次 CSV，v8 的上下文训练光是
    读数据就要十几分钟。缓存条目只读：调用方都在 build_window 里复制/派生，
    没有就地修改 `rec` 的地方。
    """
    key = (str(dataset), os.path.abspath(str(data_dir)), int(recording_id), max_frames)
    with _REC_LOCK:
        hit = _REC_CACHE.get(key)
    if hit is not None:
        return hit
    rec = _read_recording_uncached(dataset, data_dir, recording_id, max_frames)
    with _REC_LOCK:
        if len(_REC_CACHE) >= 6:
            _REC_CACHE.pop(next(iter(_REC_CACHE)))
        _REC_CACHE[key] = rec
    return rec


def _read_recording_uncached(dataset: str, data_dir: str, recording_id: int,
                             max_frames: Optional[int] = None) -> Dict[str, Any]:
    """把一个 recording 读成逐帧原始量（不做窗口裁剪）。"""
    path = reg._pick(data_dir, int(recording_id), "tracks.csv")
    if not path:
        raise SceneWindowError("recording_missing",
                               "找不到 tracks.csv：%s rec=%d" % (data_dir, recording_id),
                               {"data_dir": data_dir, "recording_id": int(recording_id)})
    rec_meta_path = reg._pick(data_dir, int(recording_id), "recordingMeta.csv")
    meta = reg._read_recording_meta(rec_meta_path, int(recording_id))
    fps_meta = reg._read_fps(rec_meta_path, int(recording_id), 25.0)
    classes = {}
    tm = reg._pick(data_dir, int(recording_id), "tracksMeta.csv")
    if tm:
        with open(tm, newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    if int(float(row.get("recordingId", recording_id))) == int(recording_id):
                        classes[int(float((row.get("trackId") or row["id"])))] = str(row.get("class") or "").lower()
                except Exception:  # noqa: BLE001
                    continue
    tracks: Dict[int, Dict[int, Dict[str, Any]]] = {}
    fmt = None
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        cols = set(rd.fieldnames or [])
        legacy = ("id" in cols and "xCenter" not in cols)
        fmt = "highd_legacy" if legacy else "levelx_new"
        for row in rd:
            try:
                if int(float(row.get("recordingId", recording_id))) != int(recording_id):
                    continue
                tid = int(float(row.get("id") if legacy else row.get("trackId")))
                f = int(float(row["frame"]))
                if max_frames is not None and f >= int(max_frames):
                    continue
                if legacy:
                    # highD 旧字段：width 列 = 车长（沿行驶方向），height 列 = 车宽。
                    # 之前按“height=车长”解读，导致车框长短轴颠倒（4.2 m 宽、1.9 m 长）。
                    w = float(row.get("height") or 2.0)
                    ln = float(row.get("width") or 4.5)
                    # highD 的 (x, y) 是**轴对齐包围盒的左上角**，不是几何中心
                    # （已用车道线核验：y + height/2 才落在车道中心线上）。
                    # 直接当中心会带来纵向 ~ln/2≈2.2 m、横向 ~w/2≈1.0 m 的系统偏差，
                    # 污染 OBB 间距 / TTC / 接触概率，并让底图叠加对不齐。
                    x, z = float(row["x"]) + ln / 2.0, float(row["y"]) + w / 2.0
                    vx = float(row.get("xVelocity") or 0.0)
                    vz = float(row.get("yVelocity") or 0.0)
                    cls = classes.get(tid, "car")
                    raw_heading = None
                    lat_offset = lane_width = None
                else:
                    x, z = float(row["xCenter"]), float(row["yCenter"])
                    w = float(row.get("width") or 2.0)
                    ln = float(row.get("length") or 4.5)
                    vx = float(row.get("xVelocity") or 0.0)
                    vz = float(row.get("yVelocity") or 0.0)
                    raw_heading = _parse_float(row, "heading", None)
                    lat_offset = _parse_float(row, "latLaneCenterOffset", None)
                    lane_width = _parse_float(row, "laneWidth", None)
                    cls = classes.get(tid) or str(row.get("class") or "car")
            except Exception:  # noqa: BLE001
                continue
            lane_raw = (row.get("laneId") if legacy else
                        (row.get("laneletId") if row.get("laneletId") not in (None, "")
                         else row.get("laneId")))
            tracks.setdefault(tid, {})[f] = {
                "x": x, "z": z, "vx": vx, "vz": vz, "width": w, "length": ln,
                "heading": raw_heading, "cls": cls,
                "lane_id": (None if lane_raw in (None, "") else str(lane_raw)),
                "lat_offset": lat_offset, "lane_width": lane_width}
    fps = float(fps_meta if fps_meta is not None else 25.0)
    # 完整性校验：上面的逐行 `except Exception: continue` 会把 **MemoryError** 一起
    # 吞掉。大 recording（exiD 00_tracks.csv 112 MB）读进内存后再读下一个，解析可能
    # 在中途耗尽内存，于是 376 条轨迹只剩 73 条而**不报任何错**，污染整批实验结果却
    # 查不出来。这里拿 tracksMeta 的轨迹数做交叉核对，缺了就直接报错。
    if classes:
        missing = set(classes) - set(tracks)
        if missing and len(missing) > max(2, 0.01 * len(classes)):
            raise SceneWindowError(
                "recording_truncated",
                "%s rec=%d 只解析出 %d/%d 条轨迹（疑似内存不足导致的静默截断）；"
                "请改为每个进程只读一个 recording"
                % (dataset, int(recording_id), len(tracks), len(classes)),
                {"data_dir": data_dir, "recording_id": int(recording_id),
                 "parsed": len(tracks), "expected": len(classes)})

    all_frames = [f for tr in tracks.values() for f in tr]
    # heading 单位：inD/rounD/exiD 的 LevelX 原始数据是度（0–360）。旧实现用
    # `abs(h)>6.5` 逐车判单位，heading=0–6.5° 的静止车会被误当成弧度。
    hs = [float(raw["heading"]) for tr in tracks.values() for raw in tr.values()
          if raw.get("heading") is not None]
    if dataset in ("inD", "rounD", "exiD") and hs and min(hs) >= 0.0 and max(hs) <= 360.0:
        heading_unit = "deg"
    elif hs and max(abs(x) for x in hs) > 6.5:
        heading_unit = "deg"
    else:
        heading_unit = "rad" if hs else "none"
    return {"dataset": dataset, "recording_id": int(recording_id), "data_dir": data_dir,
            "path": path, "fps": fps, "fps_from_meta": fps_meta is not None,
            "format": fmt, "tracks": tracks, "heading_unit": heading_unit,
            "num_frames": (max(all_frames) + 1) if all_frames else 0,
            "track_count": len(tracks), "classes": classes, "meta": meta,
            "files": {"tracks": path, "tracks_meta": tm,
                      "recording_meta": reg._pick(data_dir, int(recording_id),
                                                  "recordingMeta.csv")}}


def _yaw_for(raw: Dict[str, Any], heading_unit: str = "auto") -> float:
    vx, vz = float(raw["vx"]), float(raw["vz"])
    hd = raw.get("heading")
    if hd is None:
        return yaw_from_velocity(vx, vz)
    hd = float(hd)
    if heading_unit == "deg":
        hd_rad = math.radians(hd)
    elif heading_unit == "rad":
        hd_rad = hd
    else:
        hd_rad = math.radians(hd) if abs(hd) > 6.5 else hd
    return heading_to_yaw(hd_rad)


def _dims_for(raw: Dict[str, Any]) -> Tuple[float, float, float]:
    d = levelx._dim_from_class(str(raw.get("cls") or "car"),
                               float(raw.get("width") or 0.0),
                               float(raw.get("length") or 0.0))
    return (float(d[0]), float(d[1]), float(d[2]))


def _accel(tr: Dict[int, Dict[str, Any]], f: int, fps: float) -> Tuple[float, float]:
    """用过去三帧内最近一次观测做后向差分，防止历史读取未来。"""
    if f not in tr:
        return (0.0, 0.0)
    prev = next((ff for ff in range(f - 1, f - 4, -1) if ff in tr), None)
    if prev is None:
        return (0.0, 0.0)
    a, b = tr[prev], tr[f]
    dt = (f - prev) / float(fps)
    if dt <= 0:
        return (0.0, 0.0)
    return ((float(b["vx"]) - float(a["vx"])) / dt, (float(b["vz"]) - float(a["vz"])) / dt)


def _lane_map(tracks_raw: Dict[int, Dict[int, Dict[str, Any]]],
              heading_unit: str = "auto",
              frames: Optional[Sequence[int]] = None) -> List[Dict[str, Any]]:
    """从 exiD 的 laneletId + latLaneCenterOffset 聚合车道中心线（局部可用地图）。

    不是官方 lanelet 几何；只是用轨迹的横向偏移反推车道中心，作为
    `MapData.status=available` 的**近似**车道，并在 source/note 里写明。
    """
    groups: Dict[str, Dict[int, List[Tuple[float, float]]]] = {}
    widths: Dict[str, float] = {}
    frame_set = set(int(f) for f in frames) if frames is not None else None
    for tid, tr in tracks_raw.items():
        for f, raw in tr.items():
            if frame_set is not None and int(f) not in frame_set:
                continue
            lid = raw.get("lane_id")
            off = raw.get("lat_offset")
            if lid is None or off is None:
                continue
            yaw = _yaw_for(raw, heading_unit)
            left = (math.cos(yaw), -math.sin(yaw))
            cx = float(raw["x"]) - float(off) * left[0]
            cz = float(raw["z"]) - float(off) * left[1]
            groups.setdefault(str(lid), {}).setdefault(int(f), []).append((cx, cz))
            lw = raw.get("lane_width")
            if lw:
                widths[str(lid)] = float(lw)
    lanes = []
    for lid, by_f in sorted(groups.items()):
        if len(by_f) < 2:
            continue
        pts = []
        for f in sorted(by_f):
            arr = by_f[f]
            pts.append([round(sum(p[0] for p in arr) / len(arr), 3),
                        round(sum(p[1] for p in arr) / len(arr), 3)])
        keep = pts[::max(1, len(pts) // 24)][:32]
        lanes.append({"lane_id": lid, "centerline": keep,
                      "width_m": widths.get(lid),
                      "source": "exiD_latLaneCenterOffset"})
        if len(lanes) >= 64:
            break
    return lanes


def build_window(dataset: str, recording_id: int, current_frame: int, ego_id: int,
                 history_s: float = 2.0, future_s: float = 3.0,
                 history_frames: Optional[int] = None,
                 future_frames: Optional[int] = None,
                 data_dir: Optional[str] = None,
                 config: Optional[Dict[str, Any]] = None,
                 map_data: Optional[MapData] = None,
                 occlusion: Optional[OcclusionSpec] = None,
                 require_future: bool = True,
                 offline_gt_masking: bool = False,
                 max_frames: Optional[int] = None) -> SceneWindow:
    """构建一个统一窗口：history(≤current) + future_gt(>current)。

    `offline_gt_masking=True` 才允许 `occlusion.gt_masked`（离线评测侧）；
    在线上下文只通过 `SceneWindow.online_context()` 暴露 history。
    """
    spec = reg.spec_for(dataset, config, data_dir)
    rec = read_recording(dataset, spec.data_dir, int(recording_id), max_frames=max_frames)
    fps = float(rec["fps"])
    nf = int(rec["num_frames"])
    cur = int(current_frame)
    if cur < 0 or (nf and cur >= nf):
        raise SceneWindowError("frame_out_of_range",
                               "current_frame=%d 超出 recording 帧范围 [0,%d)" % (cur, nf),
                               {"current_frame": cur, "num_frames": nf})
    hist_n = int(history_frames) if history_frames is not None else int(round(history_s * fps))
    fut_n = int(future_frames) if future_frames is not None else int(round(future_s * fps))
    hist_frames = tuple(range(max(0, cur - max(1, hist_n) + 1), cur + 1))
    fut_frames = tuple(range(cur + 1, cur + max(1, fut_n) + 1))
    visible_fut = tuple(f for f in fut_frames if f < nf) if nf else fut_frames
    if require_future and not visible_fut:
        raise SceneWindowError("insufficient_future",
                               "当前帧 %d 之后没有未来帧（recording 末尾 %d）" % (cur, nf),
                               {"current_frame": cur, "num_frames": nf})
    tracks_raw = rec["tracks"]
    if map_data is None and dataset == "highD":
        meta = rec.get("meta") or {}
        loc = meta.get("locationId")
        if loc is not None:
            xs = [float(raw["x"]) for tr in tracks_raw.values() for f in hist_frames if (raw := tr.get(f)) is not None]
            zs = [float(raw["z"]) for tr in tracks_raw.values() for f in hist_frames if (raw := tr.get(f)) is not None]
            if xs and zs:
                try:
                    from . import highd_lanelet as HL
                    lm = HL.load_highd_lanelet(os.path.dirname(data_dir), int(loc),
                                               (min(xs), max(xs)), (min(zs), max(zs)))
                    if lm and lm.get("lanes"):
                        map_data = MapData(status="available",
                                           source="highd_lanelet2_fit",
                                           lanes=lm["lanes"],
                                           note="highD 第三方 Lanelet2；lon/lat→LevelX 坐标按历史窗口范围线性拟合（近似）")
                except Exception:  # noqa: BLE001
                    map_data = None
    if map_data is None and dataset in ("rounD", "inD"):
        from . import lanelet_map as LL
        meta = rec.get("meta") or {}
        loc = meta.get("locationId")
        origin = (meta.get("xUtmOrigin"), meta.get("yUtmOrigin"))
        if origin[0] is None or origin[1] is None:
            origin = None
        lm = LL.load_lanelet_map(dataset, data_dir, None if loc is None else int(loc),
                                 origin=origin)
        if lm and lm.get("lanes"):
            map_data = MapData(status="available", source="lanelet2_osm",
                               lanes=lm["lanes"],
                               note="Lanelet2 OSM：%s（location %s）"
                                    % (lm["path"], int(loc) if loc is not None else "?"))
    if map_data is None and dataset == "exiD":
        # exiD 官方 lanelet2 在 maps/lanelet2/<loc>_<city>.osm（与 inD/rounD 布局不同）
        from . import lanelet_map as LL
        meta = rec.get("meta") or {}
        loc = meta.get("locationId")
        origin = (meta.get("xUtmOrigin"), meta.get("yUtmOrigin"))
        if origin[0] is None or origin[1] is None:
            origin = None
        try:
            lm = LL.load_exid_lanelet(data_dir, None if loc is None else int(loc),
                                      origin=origin)
        except Exception:  # noqa: BLE001
            lm = None
        if lm and lm.get("lanes"):
            map_data = MapData(status="available", source="exid_lanelet2_osm",
                               lanes=lm["lanes"],
                               note="exiD 官方 Lanelet2：%s（location %s）"
                                    % (lm["path"], int(loc) if loc is not None else "?"))
    if map_data is None:
        lanes = _lane_map(tracks_raw, str(rec.get("heading_unit", "auto")),
                          frames=hist_frames)
        if lanes:
            map_data = MapData(status="available", source="levelx_lane_center",
                               lanes=lanes,
                               note="近似车道中心：exiD laneletId+latLaneCenterOffset 反推，非官方几何")
    if int(ego_id) not in tracks_raw:
        raise SceneWindowError("ego_missing", "ego %d 不在该 recording 里" % int(ego_id),
                               {"ego_id": int(ego_id), "tracks": sorted(tracks_raw)[:50]})
    if cur not in tracks_raw[int(ego_id)]:
        raise SceneWindowError("ego_not_visible",
                               "ego %d 在当前帧 %d 不可见" % (int(ego_id), cur),
                               {"ego_id": int(ego_id), "current_frame": cur,
                                "ego_frames": sorted(tracks_raw[int(ego_id)])[:20]})
    history: Dict[int, Dict[int, TrackState]] = {}
    future: Dict[int, Dict[int, TrackState]] = {}
    warnings: List[str] = []
    for tid, tr in tracks_raw.items():
        dims = _dims_for(next(iter(tr.values())))
        cls = str(next(iter(tr.values())).get("cls") or "car")
        for f in hist_frames:
            raw = tr.get(f)
            if raw is None:
                continue
            history.setdefault(tid, {})[f] = TrackState(
                track_id=tid, frame=f, timestamp=f / fps, position=(raw["x"], raw["z"]),
                velocity=(raw["vx"], raw["vz"]), acceleration=_accel(tr, f, fps),
                yaw=_yaw_for(raw, str(rec.get("heading_unit", "auto"))),
                dimensions=dims, cls=cls, lane_id=raw.get("lane_id"),
                valid=True)
        for f in visible_fut:
            raw = tr.get(f)
            if raw is None:
                continue
            future.setdefault(tid, {})[f] = TrackState(
                track_id=tid, frame=f, timestamp=f / fps, position=(raw["x"], raw["z"]),
                velocity=(raw["vx"], raw["vz"]), acceleration=_accel(tr, f, fps),
                yaw=_yaw_for(raw, str(rec.get("heading_unit", "auto"))),
                dimensions=dims, cls=cls, lane_id=raw.get("lane_id"),
                valid=True)
        got_hist = [f for f in hist_frames if f in tr]
        if got_hist and got_hist[0] > hist_frames[0]:
            warnings.append("track %d 在窗口起点之后才出现（f%d）" % (tid, got_hist[0]))
        if got_hist and got_hist[-1] < cur:
            warnings.append("track %d 在当前帧之前消失（f%d）" % (tid, got_hist[-1]))
    if not history:
        raise SceneWindowError("empty_window",
                               "窗口内没有任何有效状态（history 为空）",
                               {"start_frame": cur})
    occ = occlusion or OcclusionSpec()
    if occ.gt_masked and not offline_gt_masking:
        raise SceneWindowError("gt_mask_online", "occlusion.gt_masked=True 只允许离线评测侧使用")
    win = SceneWindow(
        dataset=str(dataset), recording_id=int(recording_id), fps=fps, ego_id=int(ego_id),
        start_frame=int(hist_frames[0]), end_frame=int(cur), future_frames=tuple(visible_fut),
        history=history, future_ground_truth=future,
        track_ids=tuple(sorted(set(history) | set(future))),
        map=map_data or MapData(),
        occlusion=occ, warnings=warnings,
        provenance={"schema_version": SCHEMA_VERSION, "builder": BUILDER_VERSION,
                    "dataset": dataset, "recording_id": int(recording_id),
                    "data_dir": spec.data_dir, "files": rec["files"],
                    "format": rec["format"], "fps_from_meta": bool(rec["fps_from_meta"]),
                    "history_s": float(history_s), "future_s": float(future_s),
                    "coordinate_frame": COORDINATE_FRAME})
    assert_valid(win, require_future=require_future)
    return win
