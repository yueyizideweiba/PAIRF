# -*- coding: utf-8 -*-
"""数据集注册表（Stage 1）：路径解析 + 预检 + recording 列表。

优先级（高 → 低）：
  1. 单次调用显式传入的 `override`（API 请求级）；
  2. 环境变量 `AVF_DATA_HIGHD / AVF_DATA_IND / AVF_DATA_ROUND / AVF_DATA_EXID`；
  3. 统一配置 `avf_config` 的 `data.roots.<dataset>`；
  4. 仓库默认目录（`testdata/<dataset>-dataset/...`）。

不硬编码用户机器路径：默认值只是仓库相对路径，找不到就返回 `unavailable` 并给原因。
"""
from __future__ import annotations

import csv
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .scene_contract import DatasetSpec, RecordingInfo

# __file__ = <repo>/studio/backend/experiments/dataset_registry.py → 上溯四级
# 本包现在在 <repo>/risk_avoidability/experiments/ 下（旧位置是
# <repo>/studio/backend/experiments/，需要多退一级）；仓库根 = 上三级。
REPO_ROOT = os.environ.get(
    "RISK_REPO_ROOT",
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

ENV_KEYS = {"highD": "AVF_DATA_HIGHD", "inD": "AVF_DATA_IND",
            "rounD": "AVF_DATA_ROUND", "exiD": "AVF_DATA_EXID"}

DEFAULT_DIRS = {
    "highD": "testdata/highD-dataset/highD-dataset-v1.0/data",
    "inD": "testdata/inD-dataset/data",
    "rounD": "testdata/rounD-dataset/data",
    "exiD": "testdata/exiD-dataset/data",
}

SPECS = {
    "highD": DatasetSpec(dataset="highD", data_dir=DEFAULT_DIRS["highD"],
                         fps_default=25.0, legacy_highd=True),
    "inD": DatasetSpec(dataset="inD", data_dir=DEFAULT_DIRS["inD"], fps_default=25.0),
    "rounD": DatasetSpec(dataset="rounD", data_dir=DEFAULT_DIRS["rounD"], fps_default=25.0),
    "exiD": DatasetSpec(dataset="exiD", data_dir=DEFAULT_DIRS["exiD"], fps_default=25.0),
}

DATASETS = tuple(SPECS)


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


def resolve_data_dir(dataset: str, config: Optional[Dict[str, Any]] = None,
                     override: Optional[str] = None) -> str:
    """按优先级解析数据目录（不检查是否存在）。"""
    ds = str(dataset)
    if ds not in SPECS:
        raise KeyError("未知数据集 %r（支持 %s）" % (ds, "/".join(DATASETS)))
    if override:
        return _abs(str(override))
    env = os.environ.get(ENV_KEYS[ds])
    if env:
        return _abs(env)
    if config:
        root = ((config.get("data") or {}).get("roots") or {}).get(ds)
        if root:
            return _abs(str(root))
    return _abs(DEFAULT_DIRS[ds])


def spec_for(dataset: str, config: Optional[Dict[str, Any]] = None,
             override: Optional[str] = None) -> DatasetSpec:
    base = SPECS[str(dataset)]
    return DatasetSpec(dataset=base.dataset, data_dir=resolve_data_dir(dataset, config, override),
                       fps_default=base.fps_default, legacy_highd=base.legacy_highd)


def _pick(data_dir: str, rid: int, suffix: str) -> Optional[str]:
    """与 `levelx.LevelXScene._pick` 同语义：`%02d_<suffix>` 优先，再按前缀数字匹配。"""
    if not os.path.isdir(data_dir):
        return None
    cand = os.path.join(data_dir, "%02d_%s" % (int(rid), suffix))
    if os.path.isfile(cand):
        return cand
    for name in os.listdir(data_dir):
        if name.endswith(suffix) and name.split("_")[0].isdigit():
            if int(name.split("_")[0]) == int(rid):
                return os.path.join(data_dir, name)
    return None


def list_recordings(dataset: str, data_dir: Optional[str] = None,
                    config: Optional[Dict[str, Any]] = None) -> List[int]:
    """按文件名列出 recording 编号（不读 CSV）。"""
    d = resolve_data_dir(dataset, config, data_dir)
    if not os.path.isdir(d):
        return []
    out = set()
    for name in os.listdir(d):
        if name.endswith("_tracks.csv"):
            pre = name.split("_")[0]
            if pre.isdigit():
                out.add(int(pre))
    return sorted(out)


def _read_recording_meta(rec_meta: Optional[str], rid: int) -> Dict[str, Any]:
    """从 recordingMeta.csv 读 fps / duration / numTracks；没有就返回空。"""
    if not rec_meta:
        return {}
    try:
        with open(rec_meta, newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    if int(float(row.get("recordingId", row.get("id", 0)))) != int(rid):
                        continue
                except Exception:  # noqa: BLE001
                    continue
                out: Dict[str, Any] = {}
                for key in ("frameRate", "duration", "numFrames", "numTracks", "numVehicles",
                            "locationId", "latLocation", "lonLocation",
                            "xUtmOrigin", "yUtmOrigin"):
                    try:
                        if row.get(key) not in (None, ""):
                            out[key] = float(row[key])
                    except Exception:  # noqa: BLE001
                        pass
                return out
    except Exception:  # noqa: BLE001
        return {}
    return {}


def _read_fps(rec_meta: Optional[str], rid: int, default: float) -> Optional[float]:
    if not rec_meta:
        return None
    try:
        with open(rec_meta, newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    if int(float(row.get("recordingId", 0))) == int(rid):
                        return float(row.get("frameRate") or default)
                except Exception:  # noqa: BLE001
                    continue
    except Exception:  # noqa: BLE001
        return None
    return None


def _scan_tracks(path: str, rid: int, max_rows: Optional[int] = None
                 ) -> Dict[str, Any]:
    """扫描一个 recording 的 tracks.csv：帧数、track 数、字段、缺帧样本。"""
    out = {"num_frames": 0, "track_count": 0, "rows": 0, "columns": [],
           "frames_with_data": 0, "missing_columns": []}
    if not path or not os.path.isfile(path):
        return out
    try:
        with open(path, newline="") as fh:
            rd = csv.DictReader(fh)
            cols = list(rd.fieldnames or [])
            out["columns"] = cols
            legacy = ("id" in cols and "xCenter" not in cols)
            need = (["frame", "id", "x", "y", "width", "height"] if legacy else
                    ["frame", "trackId", "xCenter", "yCenter", "width", "length", "heading"])
            out["missing_columns"] = [c for c in need if c not in cols]
            out["format"] = "highd_legacy" if legacy else "levelx_new"
            tids, frames = set(), set()
            for i, row in enumerate(rd):
                if max_rows is not None and i >= int(max_rows):
                    break
                try:
                    if int(float(row.get("recordingId", rid))) != int(rid):
                        continue
                    tids.add(int(float(row.get("id") if legacy else row.get("trackId"))))
                    frames.add(int(float(row["frame"])))
                    out["rows"] += 1
                except Exception:  # noqa: BLE001
                    continue
            out["track_count"] = len(tids)
            out["frames_with_data"] = len(frames)
            out["num_frames"] = (max(frames) + 1) if frames else 0
    except Exception as exc:  # noqa: BLE001
        out["error"] = repr(exc)
    return out


def preflight_recording(dataset: str, recording_id: int = 0, data_dir: Optional[str] = None,
                        config: Optional[Dict[str, Any]] = None,
                        max_rows: Optional[int] = None) -> RecordingInfo:
    """单个 recording 的预检：文件、fps、帧数、可用 track 数、缺失项。"""
    ds = str(dataset)
    spec = spec_for(ds, config, data_dir)
    info = RecordingInfo(dataset=ds, recording_id=int(recording_id), data_dir=spec.data_dir)
    info.provenance = {"schema_version": spec.schema_version,
                       "resolved_from": "override/env/config/default"}
    if not os.path.isdir(spec.data_dir):
        info.status = "unavailable"
        info.reasons.append("数据目录不存在：%s" % spec.data_dir)
        info.missing = ["data_dir"]
        return info
    files = {"tracks": _pick(spec.data_dir, int(recording_id), "tracks.csv"),
             "tracks_meta": _pick(spec.data_dir, int(recording_id), "tracksMeta.csv"),
             "recording_meta": _pick(spec.data_dir, int(recording_id), "recordingMeta.csv")}
    info.files = files
    info.missing = [k for k, v in files.items() if not v]
    if not files["tracks"]:
        info.status = "unavailable"
        info.reasons.append("该 recording 没有 tracks.csv（编号 %d 不存在？）" % int(recording_id))
        return info
    meta = _read_recording_meta(files["recording_meta"], int(recording_id))
    fps = (_read_fps(files["recording_meta"], int(recording_id), spec.fps_default)
           or meta.get("frameRate"))
    info.fps = float(fps if fps is not None else spec.fps_default)
    scan = _scan_tracks(files["tracks"], int(recording_id), max_rows=max_rows)
    info.num_frames = int(scan.get("num_frames", 0))
    info.track_count = int(scan.get("track_count", 0))
    # 元数据是权威的帧数/track 数；CSV 只用来判字段格式与缺列，不能因为
    # max_rows 截断就把 highD 的 22540 帧/1047 tracks 报成 158/4。
    meta_used = {}
    if meta.get("numFrames") is not None:
        info.num_frames = int(round(float(meta["numFrames"])))
        meta_used["num_frames"] = "recordingMeta.numFrames"
    elif meta.get("duration") is not None and info.fps > 0:
        # 真实 LevelX 的 duration 常是最末帧时间，帧号从 0 开始 → +1；否则末帧会被
        # build_window 的 cur >= num_frames 误判为 out_of_range。
        info.num_frames = int(round(float(meta["duration"]) * info.fps)) + 1
        meta_used["num_frames"] = "recordingMeta.duration*frameRate+1"
    n_meta = meta.get("numTracks") or meta.get("numVehicles")
    if n_meta:
        info.track_count = int(round(float(n_meta)))
        meta_used["track_count"] = "recordingMeta.numTracks/numVehicles"
    info.provenance.update({"format": scan.get("format"), "columns": scan.get("columns"),
                            "frames_with_data": scan.get("frames_with_data"),
                            "rows": scan.get("rows"), "fps_from_meta": fps is not None,
                            "counts_from_meta": meta_used})
    if scan.get("missing_columns"):
        info.status = "degraded"
        info.reasons.append("缺少必要列：%s" % scan["missing_columns"])
    if scan.get("error"):
        info.status = "unavailable"
        info.reasons.append("读取 tracks.csv 失败：%s" % scan["error"])
    if info.num_frames <= 0 or info.track_count <= 0:
        info.status = "unavailable"
        info.reasons.append("recording 为空（帧数 %d / 轨迹 %d）" % (info.num_frames,
                                                               info.track_count))
    if not files["tracks_meta"]:
        info.reasons.append("缺 tracksMeta.csv：类别退化为默认值")
    if not files["recording_meta"]:
        info.reasons.append("缺 recordingMeta.csv：fps 用默认 %.1f" % spec.fps_default)
    return info


def preflight_dataset(dataset: str, data_dir: Optional[str] = None,
                      config: Optional[Dict[str, Any]] = None,
                      recording_ids: Optional[Sequence[int]] = None,
                      deep: int = 2) -> Dict[str, Any]:
    """数据集级预检：列出 recording，并对前 `deep` 个做完整扫描（其余只查文件）。"""
    ds = str(dataset)
    spec = spec_for(ds, config, data_dir)
    out: Dict[str, Any] = {"dataset": ds, "data_dir": spec.data_dir,
                           "exists": os.path.isdir(spec.data_dir),
                           "schema_version": spec.schema_version, "recordings": [],
                           "status": "unavailable", "reasons": []}
    if not out["exists"]:
        out["reasons"].append("数据目录不存在")
        return out
    ids = list(recording_ids) if recording_ids is not None else list_recordings(ds, spec.data_dir)
    out["n_recordings"] = len(ids)
    if not ids:
        out["reasons"].append("目录里没有 *_tracks.csv")
        return out
    deep_ids = set(int(i) for i in ids[:max(0, int(deep))])
    for rid in ids:
        if int(rid) in deep_ids:
            r = preflight_recording(ds, int(rid), spec.data_dir, config)
        else:
            files = {"tracks": _pick(spec.data_dir, int(rid), "tracks.csv"),
                     "tracks_meta": _pick(spec.data_dir, int(rid), "tracksMeta.csv"),
                     "recording_meta": _pick(spec.data_dir, int(rid), "recordingMeta.csv")}
            r = RecordingInfo(dataset=ds, recording_id=int(rid), data_dir=spec.data_dir,
                              files=files,
                              missing=[k for k, v in files.items() if not v],
                              status="listed" if files["tracks"] else "unavailable")
        out["recordings"].append(r.to_dict())
    out["status"] = "ok" if all(r["status"] in ("ok", "degraded", "listed")
                                for r in out["recordings"]) else "partial"
    return out
