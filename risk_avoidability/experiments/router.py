# -*- coding: utf-8 -*-
"""实验运行器 HTTP 路由（Stage 8）：独立 APIRouter，不堆进 api_server。

在 `api_server` 里 `app.include_router(experiments_router)`（静态挂载之前）。
所有响应 numpy 安全；文件下载只允许该 job 已登记产物。
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import dataset_registry as REG
from . import jobs as JOBS
from .schemas import MethodSpec, RunConfig, SCHEMA_VERSION

router = APIRouter(prefix="/api/experiments", tags=["experiments"])
ROUTER_VERSION = "experiments-router/1.0.0"


def _clean(o: Any) -> Any:
    import numpy as np
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, float):
        import math
        return o if math.isfinite(o) else None
    return o


def _config() -> Dict[str, Any]:
    import avf_config as C
    return C.load_config()


class RunBody(BaseModel):
    config: Dict[str, Any]


class InspectBody(BaseModel):
    dataset: str
    data_dir: Optional[str] = None
    recording_id: int = 0
    frame: int = 40
    history_frames: int = 20
    horizon_s: float = 3.0
    ego: Optional[int] = None


@router.get("/datasets")
def datasets():
    cfg = _config()
    out = []
    for name in REG.DATASETS:
        try:
            spec = REG.spec_for(name, cfg, None)
            pre = REG.preflight_dataset(name, config=cfg, deep=0)
            out.append({"dataset": name, "default_dir": REG.DEFAULT_DIRS[name],
                        "current_dir": spec.data_dir,
                        "env": REG.ENV_KEYS.get(name),
                        "exists": bool(pre.get("exists")),
                        "status": pre.get("status"),
                        "n_recordings": len(pre.get("recordings") or []),
                        "reasons": pre.get("reasons") or [],
                        "note": "路径顺序：请求覆盖 > 环境变量 > 配置 > 仓库默认"})
        except Exception as e:  # noqa: BLE001
            out.append({"dataset": name, "status": "unavailable", "reasons": [repr(e)]})
    return _clean({"success": True, "schema_version": SCHEMA_VERSION, "datasets": out})


@router.get("/datasets/{dataset}/recordings")
def recordings(dataset: str, data_dir: Optional[str] = None):
    if dataset not in REG.DATASETS:
        raise HTTPException(status_code=400, detail="未知数据集：%s（可选 %s）"
                            % (dataset, list(REG.DATASETS)))
    cfg = _config()
    try:
        ids = REG.list_recordings(dataset, data_dir=data_dir, config=cfg)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="路径预检失败：%r" % (e,))
    if not ids:
        raise HTTPException(status_code=404, detail="数据目录不可用或没有 recording：%s"
                            % (data_dir or REG.DEFAULT_DIRS.get(dataset)))
    rows = []
    for rid in ids[:200]:
        try:
            info = REG.preflight_recording(dataset, rid, data_dir=data_dir,
                                           config=cfg, max_rows=400)
            rows.append({"recording_id": int(rid), "status": info.status,
                         "fps": info.fps, "num_frames": info.num_frames,
                         "n_tracks": int(info.track_count or 0),
                         "reasons": list(info.reasons or [])[:3]})
        except Exception as e:  # noqa: BLE001
            rows.append({"recording_id": int(rid), "status": "unavailable",
                         "reasons": [repr(e)]})
    return _clean({"success": True, "dataset": dataset,
                   "data_dir": data_dir or REG.resolve_data_dir(dataset, cfg),
                   "n": len(rows), "recordings": rows})


@router.post("/windows/inspect")
def inspect_window(body: InspectBody):
    if body.dataset not in REG.DATASETS:
        raise HTTPException(status_code=400, detail="未知数据集：%s" % body.dataset)
    if body.history_frames < 2 or body.history_frames > 200:
        raise HTTPException(status_code=400, detail="history_frames 必须在 [2,200]")
    if body.horizon_s <= 0 or body.horizon_s > 10:
        raise HTTPException(status_code=400, detail="horizon_s 必须在 (0,10]")
    cfg = _config()
    try:
        rec = REG.preflight_recording(body.dataset, body.recording_id,
                                      data_dir=body.data_dir, config=cfg)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="recording 预检失败：%r" % (e,))
    if rec.status != "ok":
        raise HTTPException(status_code=404, detail={"reason": "recording_unavailable",
                                                     "detail": rec.reasons})
    try:
        from . import levelx_adapter as LA
        data = LA.read_recording(body.dataset, rec.data_dir, int(body.recording_id))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="recording 读取失败：%r" % (e,))
    tracks = data.get("tracks") or {}
    fps = float(data.get("fps") or rec.fps or 25.0)
    frames = sorted({f for tr in tracks.values() for f in tr})
    if not frames:
        frames = list(range(int(rec.num_frames or 0)))
    fut = max(1, int(round(body.horizon_s * fps)))
    lo = min(frames) + body.history_frames - 1
    hi = max(frames) - fut
    if hi < lo:
        raise HTTPException(status_code=400, detail={
            "reason": "frame_window_too_short", "lo": lo, "hi": hi,
            "num_frames": rec.num_frames, "need": body.history_frames + fut})
    egos = []
    for tid, tr in tracks.items():
        n = sum(1 for f in range(int(body.frame), int(body.frame) + fut + 1) if f in tr)
        egos.append({"ego_id": int(tid), "future_frames": int(n),
                     "n_frames": len(tr)})
    egos = sorted(egos, key=lambda x: -x["future_frames"])[:20]
    chosen = (body.ego if body.ego is not None
              else (egos[0]["ego_id"] if egos else None))
    warnings: List[str] = []
    if chosen is None:
        warnings.append("没有可用自车")
    elif body.frame < lo or body.frame > hi:
        warnings.append("frame=%s 不在有效帧窗 [%s,%s]" % (body.frame, lo, hi))
    nearby = []
    if chosen is not None:
        try:
            win = LA.build_window(body.dataset, int(body.recording_id), int(body.frame),
                                  int(chosen), history_frames=int(body.history_frames),
                                  future_frames=fut, data_dir=body.data_dir,
                                  config=cfg, require_future=False)
            ctx = win.online_context()
            ego_st = (ctx.tracks.get(int(chosen)) or {}).get(int(ctx.frame))
            ex, ez = (ego_st.position if ego_st is not None else (0.0, 0.0))
            for tid, tr in ctx.tracks.items():
                st = tr.get(int(ctx.frame))
                if st is None or int(tid) == int(chosen):
                    continue
                d = ((st.position[0] - ex) ** 2 + (st.position[1] - ez) ** 2) ** 0.5
                if d > 80.0:
                    continue
                nearby.append({"track_id": int(tid), "cls": str(st.cls),
                               "pos": [round(st.position[0], 3), round(st.position[1], 3)],
                               "distance_m": round(float(d), 3),
                               "speed": round(float((st.velocity[0] ** 2 + st.velocity[1] ** 2) ** 0.5), 3)})
            nearby.sort(key=lambda x: x["distance_m"])
        except Exception as e:  # noqa: BLE001
            warnings.append("窗口构建失败：%r" % (e,))
    return _clean({"success": True, "dataset": body.dataset,
                   "recording_id": int(body.recording_id), "fps": fps,
                   "num_frames": int(rec.num_frames or 0),
                   "valid_frame_window": {"lo": int(lo), "hi": int(hi),
                                          "future_frames": int(fut)},
                   "ego_candidates": egos, "ego_selected": chosen,
                   "frame": int(body.frame), "nearby_participants": nearby[:20],
                   "warnings": warnings})


@router.post("/runs")
def create_run(body: RunBody):
    try:
        cfg = RunConfig.from_dict(dict(body.config))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="配置结构非法：%r" % (e,))
    errs = cfg.validate()
    if errs:
        raise HTTPException(status_code=400, detail={"reason": "invalid_config",
                                                     "errors": errs})
    # 后台任务会 makedirs(out_dir)；API 只允许仓库 output/ 或系统临时目录，
    # 防止客户端把任务写到任意路径。CLI 不受此限制。
    import tempfile
    repo = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    # 前端传的是仓库相对路径（output/experiments/studio）；先对仓库根解析，
    # 否则会落到 studio/backend/output 并被白名单拒绝。
    if not os.path.isabs(cfg.out_dir):
        cfg.out_dir = os.path.join(repo, cfg.out_dir)
    out = os.path.realpath(cfg.out_dir)
    allowed = [os.path.join(repo, "output"), os.path.realpath(tempfile.gettempdir())]
    if not any(out == a or out.startswith(a + os.sep) for a in allowed):
        raise HTTPException(status_code=400, detail={
            "reason": "out_dir_not_allowed",
            "detail": "out_dir 必须在仓库 output/ 或系统临时目录下：%s" % cfg.out_dir})
    # 显式模型可用性检查：gnn_multimodal 无 checkpoint → 4xx，不静默换模型
    for m in cfg.methods:
        if m.predictor == "gnn_multimodal":
            if not m.checkpoint:
                raise HTTPException(status_code=400, detail={
                    "reason": "checkpoint_missing",
                    "detail": "gnn_multimodal 需要 checkpoint；可显式改用 cv_baseline",
                    "method": m.name})
            if not os.path.isfile(m.checkpoint):
                raise HTTPException(status_code=400, detail={
                    "reason": "checkpoint_not_found", "path": m.checkpoint})
        if m.predictor not in ("cv", "ca", "legacy", "ttc", "thw", "gap",
                               "gnn_multimodal"):
            raise HTTPException(status_code=400, detail="未知 predictor=%s" % m.predictor)
    job = JOBS.manager().submit(cfg)
    return _clean({"success": True, "job_id": job["id"], "status": job["status"],
                   "fingerprint": job["fingerprint"]})


@router.get("/runs/{job_id}")
def run_status(job_id: str):
    j = JOBS.manager().get(job_id)
    if j is None:
        raise HTTPException(status_code=404, detail="job 不存在")
    light = {k: j.get(k) for k in ("id", "status", "progress", "created_at",
                                   "started_at", "finished_at", "error", "run_dir",
                                   "fingerprint", "cancel_requested", "errors")}
    light["log_tail"] = (j.get("log") or [])[-5:]
    return _clean({"success": True, "job": light})


@router.post("/runs/{job_id}/cancel")
def cancel_run(job_id: str):
    j = JOBS.manager().cancel(job_id)
    if j is None:
        raise HTTPException(status_code=404, detail="job 不存在")
    return _clean({"success": True, "job_id": job_id, "status": j["status"]})


def _run_dir(job_id: str) -> str:
    j = JOBS.manager().get(job_id)
    if j is None:
        raise HTTPException(status_code=404, detail="job 不存在")
    rd = j.get("run_dir")
    if not rd or not os.path.isdir(rd):
        raise HTTPException(status_code=409, detail="任务尚未产生结果目录")
    return rd


@router.get("/runs/{job_id}/result")
def run_result(job_id: str):
    rd = _run_dir(job_id)
    out: Dict[str, Any] = {"success": True, "job_id": job_id, "run_dir": rd}
    for name, key in (("config.json", "config"), ("metrics.json", "metrics")):
        p = os.path.join(rd, name)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                out[key] = json.load(fh)
    wdir = os.path.join(rd, "windows")
    idx = []
    if os.path.isdir(wdir):
        for fn in sorted(os.listdir(wdir)):
            if not fn.endswith(".json"):
                continue
            try:
                with open(os.path.join(wdir, fn), encoding="utf-8") as fh:
                    d = json.load(fh)
                idx.append({"file": os.path.join("windows", fn),
                            "window_id": d.get("window_id"), "method": d.get("method"),
                            "dataset": d.get("dataset"), "frame": d.get("frame"),
                            "status": d.get("status"), "phase": d.get("phase"),
                            "risk_label": d.get("risk_label"),
                            "collision": d.get("collision")})
            except Exception:  # noqa: BLE001
                continue
    out["artifacts"] = {"windows": idx, "count": len(idx),
                        "index": ["config.json", "metrics.json", "summary.csv",
                                  "manifest.json"]}
    return _clean(out)


@router.get("/runs/{job_id}/frames/{frame}")
def run_frame(job_id: str, frame: int, method: Optional[str] = None,
              window_id: Optional[str] = None):
    rd = _run_dir(job_id)
    wdir = os.path.join(rd, "windows")
    if not os.path.isdir(wdir):
        raise HTTPException(status_code=404, detail="没有窗口产物")
    cands = []
    for fn in sorted(os.listdir(wdir)):
        if not fn.endswith(".json"):
            continue
        p = os.path.join(wdir, fn)
        try:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:  # noqa: BLE001
            continue
        if int(d.get("frame", -1)) != int(frame):
            continue
        if window_id and d.get("window_id") != window_id:
            continue
        if method and d.get("method") != method:
            continue
        cands.append(d)
    if not cands:
        raise HTTPException(status_code=404, detail="该帧没有结果（检查 frame 是否在窗口内）")
    d = cands[0]
    methods = sorted({c.get("method") for c in cands})
    ego = (d.get("bev") or {}).get("ego_id")
    return _clean({"success": True, "job_id": job_id, "frame": int(frame),
                   "method": d.get("method"), "methods": methods,
                   "status": d.get("status"), "reason": d.get("reason"),
                   "phase": d.get("phase"), "risk_label": d.get("risk_label"),
                   "collision": d.get("collision"),
                   "bev": d.get("bev") or {},
                   "risk": d.get("risk") or {},
                   "prediction": d.get("prediction") or {},
                   "lrp": d.get("lrp") or {}, "control": d.get("control") or {},
                   "timing_ms": d.get("timing_ms") or {},
                   "series": d.get("series") or [],
                   "ego_id": ego,
                   "note": "只返回该窗口该帧；大数组不进 result 接口"})


@router.get("/runs/{job_id}/export")
def export_run(job_id: str, format: str = Query("json", pattern="^(json|csv)$")):
    rd = _run_dir(job_id)
    allowed = {"json": ["metrics.json", "config.json", "manifest.json"],
               "csv": ["summary.csv"]}
    name = None
    for cand in allowed[format]:
        if os.path.isfile(os.path.join(rd, cand)):
            name = cand
            break
    if name is None:
        raise HTTPException(status_code=404, detail="该任务还没有可导出的 %s 文件" % format)
    path = os.path.realpath(os.path.join(rd, name))
    if not path.startswith(os.path.realpath(rd) + os.sep):
        raise HTTPException(status_code=400, detail="非法导出路径")
    media = "application/json" if format == "json" else "text/csv"
    return FileResponse(path, media_type=media,
                        filename="%s_%s" % (job_id, name))


@router.get("/meta")
def meta():
    return {"success": True, "router_version": ROUTER_VERSION,
            "schema_version": SCHEMA_VERSION,
            "controller_default": "multimodal_mpc_v1",
            "baselines": ["cv", "ca", "legacy", "ttc", "thw", "gap"],
            "ablations": ["top1", "no_ghosts", "no_kg", "open_loop", "no_asm",
                          "no_unknown"]}
