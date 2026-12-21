# -*- coding: utf-8 -*-
"""统一实验运行器（Stage 7）：四数据集可重复跑，不绑定 4DGS scene_id。

默认 2D BEV/数值实验：LevelX 数据 → SceneWindow → 基线/主方法 → 指标 → 落盘。
4DGS/CARLA 不在本运行器依赖内。
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import platform
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from . import dataset_registry as REG
from .metrics import MetricError, aggregate, check_mass_conservation, to_csv
from .schemas import (CONFIG_SCHEMA, METRICS_SCHEMA, SCHEMA_VERSION, RunConfig,
                      WindowResult, WindowSpec, window_id)

RUNNER_VERSION = "experiment-runner/1.0.0"


class Cancelled(Exception):
    pass


class ExperimentError(ValueError):
    pass


def _sha_json(obj: Any) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()[:16]


def _now() -> float:
    return time.time()


def _mem_mb() -> Optional[float]:
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    except Exception:  # noqa: BLE001
        return None


# replay hash 不包含任何运行期耗时/内存，否则“同 seed 重放”会假失败。
_VOLATILE_KEYS = {"timing_ms", "solve_ms", "predict_ms", "kg_ms", "mpc_ms",
                  "total_ms", "elapsed_s", "memory_mb", "latency_ms"}


def _stable_row(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _stable_row(v) for k, v in obj.items()
                if str(k) not in _VOLATILE_KEYS}
    if isinstance(obj, (list, tuple)):
        return [_stable_row(v) for v in obj]
    return obj


def _pose(st):
    from .solver.primitives import pose_from_xz_yaw
    return pose_from_xz_yaw(st.position[0], st.position[1], st.yaw)


def _gt_contact_and_gap(win) -> Dict[str, Any]:
    """离线 GT：ego 与全部参与者未来帧的最小净距/OBB 接触（若有未来真值）。"""
    import phase_zones as PZ
    from .solver.primitives import obb_gap
    if not win.future_frames:
        return {"censored": True, "reason": "no_future_frames", "collision": None,
                "min_gap_m": None}
    ego_tr = win.future_ground_truth.get(int(win.ego_id)) or {}
    if not ego_tr:
        return {"censored": True, "reason": "no_ego_future", "collision": None,
                "min_gap_m": None}
    min_gap, collided, first = None, False, None
    for f in win.future_frames:
        e = ego_tr.get(int(f))
        if e is None:
            continue
        for tid, tr in win.future_ground_truth.items():
            if int(tid) == int(win.ego_id):
                continue
            o = tr.get(int(f))
            if o is None:
                continue
            gap = obb_gap(e.position, float(e.yaw), e.dimensions,
                          o.position, float(o.yaw), o.dimensions)
            min_gap = gap if min_gap is None else min(min_gap, gap)
            if PZ._contact_pred(_pose(e), list(e.dimensions), _pose(o), list(o.dimensions)):
                collided = True
                first = first if first is not None else (int(f) - int(win.end_frame)) / win.fps
    return {"censored": False, "collision": bool(collided),
            "min_gap_m": None if min_gap is None else round(float(min_gap), 4),
            "first_contact_s": first}


def _gt_lrp(win, params: Dict[str, Any], horizon_s: float) -> Dict[str, Any]:
    """离线 GT LRP：从未来某帧全力制动是否还能避开（只用于 gt_lrp）。"""
    from .solver.primitives import contacts_with, rollout, pose_from_xz_yaw
    if not win.future_frames:
        return {"status": "censored", "frame": None, "reason": "no_future_frames"}
    ego_tr = win.future_ground_truth.get(int(win.ego_id)) or {}
    last_ok = None
    frames = [int(f) for f in win.future_frames]
    for f in frames:
        e = ego_tr.get(f)
        if e is None:
            continue
        act = type("A", (), {"a_long": float(params.get("cap_brake_mps2", 7.75)),
                             "y_lat": 0.0, "t_react": float(params.get("t_react", 0.7)),
                             "jerk": 20.0, "duration": 0.8, "kind": "brake"})()
        vel = (e.velocity[0], 0.0, e.velocity[1])
        r = rollout(pose_from_xz_yaw(e.position[0], e.position[1], e.yaw), vel, act,
                    horizon_s=horizon_s, dt=0.1, params=params, dims=e.dimensions)
        ok = True
        for tid, tr in win.future_ground_truth.items():
            if int(tid) == int(win.ego_id):
                continue
            xy = [[tr[g].position[0], tr[g].position[1]] for g in frames
                  if g > f and g in tr]
            o0 = tr.get(f) or tr.get(int(win.end_frame))
            if not xy or o0 is None:
                continue
            c = contacts_with(r["poses"], e.dimensions, xy, o0.dimensions, 0.1,
                              horizon_s)
            if c["contact"]:
                ok = False
                break
        if not ok:
            break
        last_ok = int(f)
    if last_ok is None:
        return {"status": "no_event", "frame": None,
                "reason": "窗口内全力制动也无可避帧（或已接触）"}
    return {"status": "ok", "frame": int(last_ok),
            "t_s": round((last_ok - int(win.end_frame)) / win.fps, 3),
            "note": "离线 GT 标签，只作评测"}


def row_ego_id(row: Dict[str, Any]) -> int:
    """从窗口行里取 ego id；缺失返回 -1（不能用 `or -1`，0 是合法 id）。"""
    bev = row.get("bev") or {}
    v = bev.get("ego_id")
    return -1 if v is None else int(v)


def apply_lrp_correction(rows: Sequence[Dict[str, Any]],
                         temporal: Dict[str, Any],
                         min_evidence: int = 3) -> Dict[str, Any]:
    """已兑现 LRP 误差 → 后验校正（Stage 5 的 LRP 校正接进主链）。

    在线只允许用"已经发生的事"：`first_occurrence` 之前的所有帧的 LRP 在 occurrence
    被观测到之后就是兑现值，因此 occurrence 之后的帧才可以拿它做误差校正。
    只改 `lrp.corrected`（raw 保留），执行帧仍取 p10，gt_lrp 不动。
    """
    from .kg_correction import lrp_correct as LRPC
    occ = (temporal.get("boundaries") or {}).get("first_occurrence")
    crit = temporal.get("criterion_lrp")
    out = {"schema_version": "lrp-correction-wiring/1.0.0",
           "status": "unavailable", "reason": None, "n_errors": 0, "applied": 0,
           "criterion_lrp": crit, "first_occurrence": occ}
    if occ is None:
        out["reason"] = "no_occurrence_realized"
        return out
    if crit is None:
        out["reason"] = "no_criterion_lrp"
        return out
    errors = []
    for r in rows:
        if int(r.get("frame", 0)) >= int(occ):
            break
        l = r.get("lrp") or {}
        if l.get("forecast_p50") is not None:
            errors.append({"predicted": float(l["forecast_p50"]),
                           "actual": float(crit)})
    out["n_errors"] = len(errors)
    if len(errors) < int(min_evidence):
        out["reason"] = "insufficient_realized_errors:%d<%d" % (len(errors), int(min_evidence))
        return out
    for r in rows:
        f = int(r.get("frame", 0))
        if f <= int(occ):
            continue
        l = r.setdefault("lrp", {})
        raw = {"t_lrp_p10": l.get("forecast_p10"), "t_lrp_p50": l.get("forecast_p50"),
               "t_lrp_p90": l.get("forecast_p90"),
               "status": l.get("forecast_status"),
               "confidence": l.get("forecast_confidence"),
               "abstain": l.get("forecast_status") != "ok"}
        res = LRPC.correct(raw, errors, now_frame=f, min_evidence=int(min_evidence))
        l["corrected"] = res.get("corrected")
        l["corrected_status"] = res.get("status")
        l["corrected_reason"] = res.get("reason")
        l["corrected_execution"] = res.get("executable")
        l["corrected_evidence_n"] = res.get("evidence_n")
        if res.get("corrected"):
            out["applied"] += 1
    out["status"] = "ok" if out["applied"] else "abstain"
    return out


CLASS_MASS_KG = (("trailer", 15000.0), ("truck", 8000.0), ("bus", 12000.0),
                 ("motorcycle", 300.0), ("bicycle", 90.0), ("pedestrian", 80.0),
                 ("car", 1500.0), ("vehicle", 1500.0))


def _mass_kg(cls: Any) -> float:
    key = str(cls or "").strip().lower()
    for name, m in CLASS_MASS_KG:
        if name in key:
            return float(m)
    return 1500.0


def pair_geometry(ctx, other_id: int) -> str:
    """ego 视角下对方方位：front / rear / side / oncoming（用于残余风险方向修正）。"""
    ego_st = (ctx.tracks.get(int(ctx.ego_id)) or {}).get(int(ctx.frame))
    other = (ctx.tracks.get(int(other_id)) or {}).get(int(ctx.frame))
    if ego_st is None or other is None:
        return "front"
    dx = float(other.position[0]) - float(ego_st.position[0])
    dz = float(other.position[1]) - float(ego_st.position[1])
    yaw = float(ego_st.yaw)
    fwd = (math.sin(yaw), math.cos(yaw))
    left = (math.cos(yaw), -math.sin(yaw))
    lon = dx * fwd[0] + dz * fwd[1]
    lat = dx * left[0] + dz * left[1]
    if abs(lon) >= abs(lat):
        if lon < 0:
            return "rear"
        # 迎面：对方速度与 ego 朝向的点积为负
        v_o = (float(other.velocity[0]), float(other.velocity[1]))
        if (v_o[0] * fwd[0] + v_o[1] * fwd[1]) < -0.5:
            return "oncoming"
        return "front"
    return "side"


def residual_for(res, ctx) -> Dict[str, Any]:
    """06 的残余风险上界 R：对最危险的参与者，用 u_e* 的碰撞样本估严重度。"""
    from .outputs import residual as RES
    best = getattr(res, "best_ue", None) or getattr(res, "best_emergency", None)
    if best is None:
        return {"status": "unavailable", "reason": "no_emergency_action"}
    per = getattr(best, "per_participant", {}) or {}
    pid = max(per, key=lambda k: float(per[k])) if per else None
    ego_st = (ctx.tracks.get(int(ctx.ego_id)) or {}).get(int(ctx.frame))
    other = ((ctx.tracks.get(int(pid)) or {}).get(int(ctx.frame))
             if pid is not None else None)
    m_ego = _mass_kg(getattr(ego_st, "cls", "car")) if ego_st is not None else 1500.0
    m_other = _mass_kg(getattr(other, "cls", "car")) if other is not None else 1500.0
    cls = str(getattr(other, "cls", "") or "").lower() if other is not None else ""
    vru = any(k in cls for k in ("pedestrian", "bicycle", "motorcycle", "vru"))
    geom = pair_geometry(ctx, int(pid)) if pid is not None else "front"
    out = RES.residual_risk(best, masses=(m_ego, m_other), geometry=geom, vru=vru)
    out["participant_id"] = None if pid is None else int(pid)
    return out


def confidence_view(forecast_confidence: Any, friction_p95: Any,
                    source: str = "forecast_confidence") -> Dict[str, Any]:
    """06 的执行置信度：预测概率 × 附着余量（1 − 附着利用率）。

    图上的"附着利用率"若直接相乘会让"没制动"的帧置信度为 0，语义不通；
    这里用剩余附着裕度，利用率越高（越接近 μ 极限）执行置信度越低，
    同时把原始利用率与模型置信度都保留，前端可自行换口径。
    """
    if forecast_confidence is None:
        return {"value": None, "status": "no_prediction_probability",
                "prediction_probability": None, "source": source,
                "attach_utilization": friction_p95, "attach_margin": None,
                "figure_value": None,
                "formula": "confidence = 预测概率 × (1 − 附着利用率)",
                "figure_formula": "置信度 = 预测概率 × 附着利用率"}
    if friction_p95 is None:
        return {"value": round(float(forecast_confidence), 4), "status": "no_friction_measure",
                "prediction_probability": float(forecast_confidence), "source": source,
                "attach_utilization": None, "attach_margin": None,
                "figure_value": None,
                "formula": "confidence = 预测概率 × (1 − 附着利用率)",
                "figure_formula": "置信度 = 预测概率 × 附着利用率",
                "note": "未跑闭环，附着项按 1 处理；图上口径需要利用率，故 figure_value=None"}
    util = max(0.0, min(1.0, float(friction_p95)))
    margin = 1.0 - util
    out = {"value": round(float(forecast_confidence) * margin, 4), "status": "ok",
           "prediction_probability": float(forecast_confidence), "source": source,
           "attach_utilization": util, "attach_margin": round(margin, 4),
           "figure_value": round(float(forecast_confidence) * util, 4),
           "formula": "confidence = 预测概率 × (1 − 附着利用率)",
           "figure_formula": "置信度 = 预测概率 × 附着利用率",
           "note": "value 用剩余附着裕度（利用率越高执行越不可信）；figure_value 是图上字面口径，"
                   "未制动时恒为 0，仅供对齐"}
    if float(forecast_confidence) <= 1e-9:
        out["note"] = "预测概率为 0（无越界模态）：置信度按定义为 0，不等于'模型不可信'"
    return out


def _prediction_metrics(batch, win, n_pred: int) -> Dict[str, Any]:
    try:
        from .prediction.metrics import min_ade_fde
        gt = []
        fps = win.fps
        dt = float(batch.dt)
        times = [(i + 1) * dt for i in range(len(batch.modes[0].xy))]
        ego_tr = win.future_ground_truth.get(int(win.ego_id)) or {}
        for t in times:
            f = int(round(win.end_frame + t * fps))
            st = ego_tr.get(f)
            if st is None:
                continue
            gt.append([st.position[0], st.position[1]])
        if len(gt) < 2:
            return {"ade": None, "fde": None, "miss": None, "coverage": None,
                    "p_unknown": float(batch.p_unknown), "mass_error": None,
                    "reason": "gt_future_insufficient"}
        m = min_ade_fde([{"xy": mm.xy, "prob": mm.prob} for mm in batch.modes], gt)
        mass = abs(sum(mm.prob for mm in batch.modes) + batch.p_unknown - 1.0)
        try:
            check_mass_conservation([mm.prob for mm in batch.modes], batch.p_unknown)
        except MetricError as exc:
            return {"ade": None, "fde": None, "miss": None, "coverage": None,
                    "p_unknown": float(batch.p_unknown), "mass_error": mass,
                    "reason": str(exc)}
        return {"ade": round(float(m["min_ade"]), 4), "fde": round(float(m["min_fde"]), 4),
                "miss": bool(m["min_fde"] > 2.0), "coverage": None,
                "p_unknown": round(float(batch.p_unknown), 6),
                "mass_error": round(float(mass), 9), "n_modes": int(batch.k)}
    except Exception as exc:  # noqa: BLE001
        return {"ade": None, "fde": None, "miss": None, "coverage": None,
                "p_unknown": None, "mass_error": None, "reason": repr(exc)}


class ExperimentRunner:
    def __init__(self, cfg: RunConfig, log_fn: Optional[Callable[[str], None]] = None,
                 cancel_fn: Optional[Callable[[], bool]] = None,
                 progress_fn: Optional[Callable[[int, int, WindowSpec], None]] = None):
        self.cfg = cfg
        self.log = log_fn or (lambda m: None)
        self.cancel_fn = cancel_fn or (lambda: False)
        self.progress_fn = progress_fn or (lambda done, total, spec: None)
        errs = cfg.validate()
        if errs:
            raise ExperimentError("; ".join(errs))
        self.fp = cfg.fingerprint()
        self.run_dir = os.path.join(cfg.out_dir, "fp-%s" % self.fp)
        os.makedirs(self.run_dir, exist_ok=True)
        self._cfg_avf = None
        # KG 收紧后的 ε 按 (dataset, recording, method) 在窗口之间传递
        self._kg_eps: Dict[Tuple[str, int, str], float] = {}
        # 预测落点缓存：键 (dataset, recording, method, target_frame) → {pid: [各模态末点]}。
        # 到 target_frame 时用当前观测算 min-FDE，给 KG 节点的 pred_error 提供**已兑现**证据。
        self._pred_targets: Dict[Tuple[str, int, str, int], Dict[int, List[List[float]]]] = {}
        # 已兑现误差序列（T4 resid_jump 的证据）：(ds,rid,method) → {frame: min_fde}
        self._err_hist: Dict[Tuple[str, int, str], Dict[int, float]] = {}
        # 物理 LRP 概率的逐帧历史（LRP 边界门控的持久性证据）：
        # (ds,rid,method) → {frame: lrp_probability}
        self._lrp_hist: Dict[Tuple[str, int, str], Dict[int, float]] = {}
        self._kg_snaps: Dict[Tuple[str, int, str], Dict[int, dict]] = {}

    # ---------------------------------------------------------------- planning
    def config_avf(self):
        if self._cfg_avf is None:
            import avf_config as C
            self._cfg_avf = C.load_config()
        return self._cfg_avf

    def resolve_dir(self, ds) -> str:
        return REG.resolve_data_dir(ds.name, self.config_avf(), override=ds.data_dir)

    def _unknown_kwargs(self) -> Dict[str, Any]:
        """r_u 口径：默认 reachability；配置成 calibrated 时读证据文件。

        证据样本不足（status != ok）就退回上界，不让"少样本校准"变成乐观偏置。
        """
        pol = str(getattr(self.cfg, "unknown_policy", "reachability") or "reachability")
        agg = str(getattr(self.cfg, "unknown_aggregation", "max") or "max")
        base = {"unknown_aggregation": agg}
        if pol != "calibrated":
            # 原实现把任何非 calibrated 的 policy 都强制成 upper_bound，
            # 于是配置里写 reachability 也会被静默丢掉。只有 calibrated 需要
            # 证据文件；reachability/upper_bound 都应原样下传。
            return dict(base, unknown_policy=pol, unknown_evidence=None)
        path = getattr(self.cfg, "unknown_evidence", None)
        if not path or not os.path.isfile(path):
            return dict(base, unknown_policy="upper_bound", unknown_evidence=None)
        try:
            with open(path, encoding="utf-8") as fh:
                ev = json.load(fh)
        except Exception:  # noqa: BLE001
            return dict(base, unknown_policy="upper_bound", unknown_evidence=None)
        if ev.get("status") not in (None, "ok"):
            return dict(base, unknown_policy="upper_bound", unknown_evidence=ev)
        return dict(base, unknown_policy="calibrated", unknown_evidence=ev)

    def plan_windows(self) -> List[WindowSpec]:
        out: List[WindowSpec] = []
        for ds in self.cfg.datasets:
            try:
                ddir = self.resolve_dir(ds)
                if not os.path.isdir(ddir):
                    self.log("数据不可用 %s: 目录不存在 %s" % (ds.name, ddir))
                    continue
                recs = ds.recordings or REG.list_recordings(ds.name, config=self.config_avf())
            except Exception as exc:  # noqa: BLE001
                self.log("数据不可用 %s: %r" % (ds.name, exc))
                continue
            if ds.max_recordings:
                recs = recs[:int(ds.max_recordings)]
            for rid in recs:
                for k in range(int(self.cfg.max_windows_per_recording)):
                    frame = int(self.cfg.start_frame) + k * int(self.cfg.frame_stride)
                    out.append(WindowSpec(window_id=window_id(ds.name, rid, frame, None),
                                          dataset=ds.name, recording_id=int(rid),
                                          frame=frame))
        return out

    # ---------------------------------------------------------------- run
    def run(self) -> Dict[str, Any]:
        t0 = _now()
        windows = self.plan_windows()
        if not windows:
            self._write_json(os.path.join(self.run_dir, "config.json"), self.cfg.to_dict())
            self._write_json(os.path.join(self.run_dir, "env.json"), self._env())
            err = [{"window_id": None,
                    "error": "no_windows_planned：数据不可用或选择为空"}]
            self._write_manifest(os.path.join(self.run_dir, "manifest.json"), [],
                                 [], err, "failed", False, t0)
            return {"status": "failed", "run_dir": self.run_dir,
                    "fingerprint": self.fp, "n_windows": 0, "n_completed": 0,
                    "elapsed_s": 0.0,
                    "errors": err,
                    "report": {"schema_version": METRICS_SCHEMA, "n_windows": 0,
                               "datasets": {}, "overall": {}},
                    "replay_hash": _sha_json({"fp": self.fp, "rows": []})}
        manifest_path = os.path.join(self.run_dir, "manifest.json")
        done = self._load_done() if self.cfg.resume else {}
        self._write_json(os.path.join(self.run_dir, "config.json"), self.cfg.to_dict())
        self._write_json(os.path.join(self.run_dir, "env.json"), self._env())
        rows: List[Dict[str, Any]] = list(done.get("rows", {}).values())
        completed = set(done.get("completed", []))
        status = "succeeded"
        errors: List[Dict[str, Any]] = list(done.get("errors", []))
        cancelled = False
        try:
            total = len(windows)
            for i, spec in enumerate(windows):
                if self.cancel_fn():
                    cancelled = True
                    raise Cancelled("cancelled_at_window_boundary")
                if spec.window_id in completed:
                    self.log("[skip] %s（断点续跑）" % spec.window_id)
                    continue
                self.log("[%d/%d] %s" % (i + 1, total, spec.window_id))
                try:
                    rs = self.run_window(spec)
                    for r in rs:
                        key = "%s::%s" % (r.window_id, r.method)
                        rows = [x for x in rows if "%s::%s" % (x["window_id"], x["method"]) != key]
                        rows.append(r.to_dict())
                        self._write_json(os.path.join(self.run_dir, "windows",
                                                      key.replace("::", "__") + ".json"),
                                         r.to_dict())
                    completed.add(spec.window_id)
                except Cancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    err = {"window_id": spec.window_id, "error": repr(exc),
                           "traceback": traceback.format_exc()[-2000:]}
                    errors.append(err)
                    self.log("[error] %s: %r" % (spec.window_id, exc))
                self.progress_fn(i + 1, total, spec)
                self._write_manifest(manifest_path, windows, rows, errors, "running",
                                     cancelled=False, started=t0)
        except Cancelled:
            status = "cancelled"
        except Exception as exc:  # noqa: BLE001
            status = "failed"
            errors.append({"window_id": None, "error": repr(exc)})
        # 逐窗口错误不能静默成 succeeded；部分完成也标 failed，错误与产物一起保留。
        if status == "succeeded" and errors:
            status = "failed"
        elapsed = round(_now() - t0, 3)
        kg_sequences = self._kg_sequence(rows)
        temporal = self._temporal_sequences(rows)
        report = aggregate(rows)
        report["temporal"] = temporal
        report["kg_sequences"] = kg_sequences
        # 时间序列在聚合阶段才生成，重写窗口文件，保证 /frames 能读到 series。
        for r in rows:
            wp = os.path.join(self.run_dir, "windows",
                              ("%s__%s" % (r.get("window_id"), r.get("method")))
                              .replace("::", "__") + ".json")
            if os.path.isfile(wp):
                self._write_json(wp, r)
        report["run"] = {"schema_version": SCHEMA_VERSION, "runner": RUNNER_VERSION,
                         "fingerprint": self.fp, "status": status,
                         "n_windows_planned": len(windows),
                         "n_windows_completed": len(completed),
                         "elapsed_s": elapsed,
                         "config": self.cfg.to_dict(),
                         "seed": self.cfg.seed,
                         "results_hash": _sha_json(rows),
                         "errors": len(errors)}
        self._write_json(os.path.join(self.run_dir, "metrics.json"), report)
        with open(os.path.join(self.run_dir, "summary.csv"), "w", encoding="utf-8") as fh:
            fh.write(to_csv(report))
        self._write_manifest(manifest_path, windows, rows, errors, status, cancelled, t0)
        if errors:
            with open(os.path.join(self.run_dir, "errors.jsonl"), "w",
                      encoding="utf-8") as fh:
                for e in errors:
                    fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        stable_rows = [_stable_row(r) for r in rows]
        return {"status": status, "run_dir": self.run_dir, "fingerprint": self.fp,
                "n_windows": len(windows), "n_completed": len(completed),
                "elapsed_s": elapsed, "errors": errors, "report": report,
                "replay_hash": _sha_json({"fp": self.fp, "rows": stable_rows})}

    # ---------------------------------------------------------------- window
    def run_window(self, spec: WindowSpec) -> List[WindowResult]:
        from . import levelx_adapter as LA
        data_dir = self.resolve_dir(next(d for d in self.cfg.datasets
                                         if d.name == spec.dataset))
        fut = int(round(float(self.cfg.horizon_s) * 25.0))
        rec = LA.read_recording(spec.dataset, data_dir, int(spec.recording_id))
        fut = int(round(float(self.cfg.horizon_s) * float(rec["fps"])))
        ego = self._pick_ego(spec, rec, data_dir, fut)
        win = LA.build_window(spec.dataset, int(spec.recording_id), int(spec.frame),
                              int(ego), history_frames=int(self.cfg.history_frames),
                              future_frames=fut, data_dir=data_dir,
                              config=self.config_avf(), require_future=True)
        gt = _gt_contact_and_gap(win)
        results = []
        for m in self.cfg.methods:
            t0 = _now()
            r = WindowResult(window_id=spec.window_id, dataset=spec.dataset,
                             recording_id=int(spec.recording_id), frame=int(spec.frame),
                             method=m.name, schema_version=SCHEMA_VERSION)
            r.timing_ms = {"total_ms": None}
            try:
                self._eval_method(m, win, r, gt)
            except Exception as exc:  # noqa: BLE001
                r.status = "error"
                r.reason = repr(exc)
            r.timing_ms["total_ms"] = round((_now() - t0) * 1e3, 3)
            r.timing_ms["memory_mb"] = _mem_mb()
            results.append(r)
        return results

    def _pick_ego(self, spec, rec, data_dir, fut) -> int:
        if str(self.cfg.ego).lower() not in ("auto", "none"):
            return int(self.cfg.ego)
        from . import levelx_adapter as LA
        best, best_n = None, -1
        for tid, tr in rec["tracks"].items():
            # 当前帧必须可见；否则会在窗口构建时 ego_not_visible（resume 时尤其明显）。
            if int(spec.frame) not in tr:
                continue
            n = sum(1 for f in range(int(spec.frame), int(spec.frame) + int(fut) + 1)
                    if f in tr)
            if n > best_n:
                best, best_n = int(tid), n
        if best is None:
            raise ExperimentError("recording %s 没有可用轨迹" % spec.recording_id)
        return best

    # 场景级求解只覆盖当前帧可见、且位于 ego 周围的参与者；不再是写死的 2 个。
    PARTICIPANT_RADIUS_M = 60.0
    PARTICIPANT_MAX = 5

    def _participant_ids(self, ctx) -> List[int]:
        """当前帧可见、距 ego 在半径内、按距离排序的参与者（不含 ego）。"""
        ego_st = (ctx.tracks.get(int(ctx.ego_id)) or {}).get(int(ctx.frame))
        if ego_st is None:
            return []
        cands = []
        for tid, tr in ctx.tracks.items():
            st = tr.get(int(ctx.frame))
            if st is None or int(tid) == int(ctx.ego_id):
                continue
            d = math.hypot(st.position[0] - ego_st.position[0],
                           st.position[1] - ego_st.position[1])
            if d <= float(self.PARTICIPANT_RADIUS_M):
                cands.append((float(d), int(tid)))
        cands.sort()
        ids = [t for _, t in cands[:int(self.PARTICIPANT_MAX)]]
        if not ids:
            # 半径内没有车时也不要“无参与者求解”；退化为最近的一辆（若有）
            for tid, tr in ctx.tracks.items():
                if int(tid) == int(ctx.ego_id) or tr.get(int(ctx.frame)) is None:
                    continue
                st = tr[int(ctx.frame)]
                ids.append(int(tid))
                break
        return ids

    def _predict_participant(self, ctx, pid: int, m, predictor=None):
        """为单个参与者预测未来；cv/ca/gnn 使用同一条入口，参数一致。

        共形校准必须作用到**参与者**批次：接触概率用的是他人预测的协方差，
        只校准 ego 会让 P_hit 失去覆盖保证（实测同一帧 0.038 与 0.214 的差别）。
        """
        c2 = dataclasses.replace(ctx, ego_id=int(pid))
        if m.predictor in ("cv", "ca"):
            from .prediction.baselines import predict_baseline
            return predict_baseline(c2,
                                    model_type=("cv_baseline" if m.predictor == "cv"
                                                else "ca_baseline"),
                                    horizon_s=float(self.cfg.horizon_s),
                                    dt=float(self.cfg.dt_pred))
        if m.predictor in ("gnn_multimodal", "v8_graph_gru"):
            if predictor is None:
                raise RuntimeError("%s 缺少 Predictor 实例" % m.predictor)
            return predictor.predict(c2)
        if m.predictor == "qtp":
            if predictor is None:
                raise RuntimeError("qtp 缺少 Predictor 实例")
            b = predictor.predict(c2)
            b, _cfi = self._apply_conformal(b, str(ctx.dataset), ctx=ctx, pid=pid)
            return b
        raise ValueError("不支持参与者预测的 predictor=%r" % (m.predictor,))

    def _conformal_cal(self):
        """惰性加载共形校准；加载失败只记一次原因，不每帧抛。"""
        if getattr(self, "_cf_cache", "unset") != "unset":
            return self._cf_cache
        self._cf_cache = None
        self._cf_reason = "not_configured"
        path = getattr(self.cfg, "conformal", None)
        if path:
            try:
                from .prediction import conformal as CF
                self._cf_cache = CF.load(path)
                self._cf_reason = "ok" if self._cf_cache else "file_missing"
            except Exception as exc:  # noqa: BLE001
                self._cf_cache = None
                self._cf_reason = "load_failed:%r" % (exc,)
        return self._cf_cache

    def _apply_conformal(self, batch, dataset: str, ctx=None, pid=None):
        cal = self._conformal_cal()
        if cal is None:
            return batch, {"applied": False, "reason": getattr(self, "_cf_reason",
                                                               "not_configured")}
        from .prediction import conformal as CF
        # 归一化（自适应）共形需要当前参与者的场景难度特征；ctx/pid 缺一则
        # 退回到纯 Mondrian（按数据集分组）半径，apply_to_batch 会在 info 里
        # 如实标出 difficulty_applied=False，不静默当作已自适应处理。
        feats = CF.difficulty_features(ctx, int(pid)) if (ctx is not None
                                                           and pid is not None) else None
        return CF.apply_to_batch(batch, cal, group=str(dataset), difficulty_feats=feats)

    def _eval_method(self, m, win, r: WindowResult, gt) -> None:
        t_pred0 = _now()
        ctx = win.online_context()
        phys_lrp = None
        batch = None
        predictor = None
        forecast_prior = None
        forecast_pid = None
        if m.predictor in ("cv", "ca"):
            from .prediction.baselines import predict_baseline
            batch = predict_baseline(ctx, model_type=m.predictor + "_baseline"
                                     if False else ("cv_baseline" if m.predictor == "cv"
                                                    else "ca_baseline"),
                                     horizon_s=float(self.cfg.horizon_s),
                                     dt=float(self.cfg.dt_pred))
            r.prediction = _prediction_metrics(batch, win, len(batch.modes))
        elif m.predictor == "qtp":
            from .prediction.predictor_qtp import PredictorQTP
            if not m.checkpoint or not os.path.isfile(m.checkpoint):
                r.status = "unavailable"; r.reason = "checkpoint_missing"; return
            try:
                predictor = PredictorQTP(checkpoint_path=m.checkpoint,
                                         horizon_s=float(self.cfg.horizon_s),
                                         dt=float(self.cfg.dt_pred),
                                         max_hist=int(self.cfg.history_frames))
                batch = predictor.predict(ctx)
                r.prediction = _prediction_metrics(batch, win, len(batch.modes))
            except Exception as exc:  # noqa: BLE001
                r.status = "unavailable"; r.reason = "predict_failed:%r" % (exc,); return
        elif m.predictor in ("gnn_multimodal", "v8_graph_gru"):
            from .prediction.predictor import Predictor
            if not m.checkpoint or not os.path.isfile(m.checkpoint):
                r.status = "unavailable"
                r.reason = "checkpoint_missing"
                return
            try:
                from .prediction import calibration as CAL
                cal = CAL.load(m.calibration) if m.calibration and os.path.isfile(m.calibration) else None
                if m.predictor == "v8_graph_gru":
                    from .prediction.predictor_v8 import PredictorV8
                    predictor = PredictorV8(checkpoint_path=m.checkpoint,
                                            horizon_s=float(self.cfg.horizon_s),
                                            dt=float(self.cfg.dt_pred),
                                            max_hist=int(self.cfg.history_frames),
                                            calibration=cal)
                else:
                    predictor = Predictor(checkpoint_path=m.checkpoint, calibration=cal,
                                          horizon_s=float(self.cfg.horizon_s),
                                          dt=float(self.cfg.dt_pred),
                                          max_hist=int(self.cfg.history_frames))
                batch = predictor.predict(ctx)
                r.prediction = _prediction_metrics(batch, win, len(batch.modes))
            except Exception as exc:  # noqa: BLE001
                r.status = "unavailable"
                r.reason = "predict_failed:%r" % (exc,)
                return
        # ---- 共形预测区域校准：把 σ 乘上有覆盖保证的半径 q̂_t
        # 这一步必须在送进求解器之前做，否则 P_hit 不是诚实上界。
        if batch is not None:
            batch, _cfi = self._apply_conformal(batch, str(win.dataset),
                                               ctx=ctx, pid=getattr(ctx, "ego_id", None))
            r.prediction = dict(r.prediction or {})
            r.prediction["conformal"] = _cfi
        r.timing_ms["predict_ms"] = round((_now() - t_pred0) * 1e3, 3)
        r.bev = self._bev_payload(win, batch)

        # ---- 风险/相态
        t_solve0 = _now()
        eps = float(self._kg_eps.get((str(win.dataset), int(win.recording_id), str(m.name)),
                                     float(self.cfg.epsilon)))
        params = dict(self.cfg.dynamics)
        params.setdefault("lateral_clearance_margin_m", 0.2)
        if m.predictor in ("ttc", "thw", "gap"):
            r.risk, r.phase = self._threshold_baseline(m.predictor, win, params)
        elif m.predictor == "legacy":
            r.risk, r.phase = self._legacy_baseline(win, params)
        else:
            if str(getattr(self.cfg, "risk_model_version", "")) != "action_conditioned_v2":
                r.status = "unavailable"
                r.reason = ("risk_model_version=%s：统一 runner 不实现旧逐模态语义；"
                            "请把 risk_model_version 设为 action_conditioned_v2，"
                            "或使用旧接口" % getattr(self.cfg, "risk_model_version", None))
                return
            from .solver import action_conditioned_solver as ACS
            participants = self._participant_ids(ctx)
            if not participants:
                r.status = "unavailable"
                r.reason = "no_participant：当前帧没有可用于风险求解的其他参与者"
                return
            batches: Dict[int, Any] = {}
            pred_errors = []
            for pid in participants:
                try:
                    batches[int(pid)] = self._predict_participant(ctx, int(pid), m,
                                                                  predictor=predictor)
                except Exception as exc:  # noqa: BLE001
                    pred_errors.append({"track_id": int(pid), "error": repr(exc)})
            if pred_errors:
                # 不允许用 ego 的预测/其他参与者的预测冒充失败者
                r.status = "unavailable"
                r.reason = "participant_prediction_failed: %s" % pred_errors[:3]
                r.risk = {"quality_flags": ["participant_prediction_missing"],
                          "participants": participants, "prediction_errors": pred_errors,
                          "degraded": True}
                return
            self._register_pred_targets(win, m, ctx, batches, batch)
            ghost_payload = None
            ghost_error = None
            if str(getattr(self.cfg, "occlusion", "none")) != "none":
                try:
                    from .prediction import ghosts as GH
                    occ = self._occlusion_spec(ctx)
                    if occ is None:
                        raise RuntimeError("occlusion disabled")
                    gs = GH.generate(ctx, occ,
                                     horizon_s=float(self.cfg.horizon_s),
                                     dt=float(self.cfg.dt_pred))
                    budget = float(batch.p_unknown) if batch is not None else 0.0
                    # 无条件缩放：即使 total_mass<=budget 也要把剩余预算记成
                    # residual_unknown，否则剩余 p_u 会被静默丢掉（预算不守恒）。
                    gs = gs.scaled_to(budget)
                    payload = gs.to_solver_form()
                    payload.update({"dt": float(self.cfg.dt_pred),
                                    "tau_occ": float(gs.tau_occ),
                                    "p_merge": float(gs.p_merge),
                                    "merge_decision": str(gs.merge_decision),
                                    "budget": float(budget)})
                    if gs.merge_decision != "merge_to_solver" or not gs.hypotheses:
                        # p_merge<τ_occ：假设保留在审计里，但不进碰撞评估；
                        # 预算全部回收到未知项，由求解器的 r_u 承接（守恒）。
                        payload["hypotheses"] = []
                        payload["total_mass"] = 0.0
                        payload["total_mass_raw"] = round(float(gs.total_mass), 6)
                        payload["n_hypotheses_raw"] = len(gs.hypotheses)
                        payload["sources_raw"] = len(gs.source_mass)
                        payload["residual_unknown"] = float(budget)
                        payload["note"] = ("p_merge=%.3f<τ_occ=%.2f：幽灵保留为未知量"
                                           % (float(gs.p_merge), float(gs.tau_occ)))
                    ghost_payload = payload
                except Exception as exc:  # noqa: BLE001
                    ghost_error = repr(exc)
            # 物理 LRP 在主求解之前算：它既是 KG 的第二通道（边界门控），
            # 也是后面 06 输出的复用来源，全程只算一次。KG 的冲突边要带 `lrp_s`。
            phys_lrp = None
            if batch is not None:
                try:
                    from .outputs import physical_lrp as PL
                    _lp = dict(batches or {})
                    _lp[int(ctx.ego_id)] = batch
                    phys_lrp = PL.compute(
                        ctx, _lp, a_max=float(params.get("a_max_mps2", 6.0)),
                        t_delay=float(params.get("t_delay_s", 0.3)),
                        dt=float(self.cfg.dt_pred),
                        lane_aware=(bool(getattr(self.cfg, "use_lrp_gate", False))
                                    and bool(getattr(self.cfg, "lrp_gate_lane_aware", True))))
                except Exception:  # noqa: BLE001
                    phys_lrp = None
            lrp_gate = self._lrp_gate(ctx, phys_lrp, str(m.name))
            try:
                res = ACS.solve(ctx, batches,
                                params, horizon_s=float(self.cfg.horizon_s),
                                dt=min(0.2, float(self.cfg.dt_pred)),
                                epsilon=eps, samples_per_mode=int(self.cfg.samples_per_mode),
                                estimator=str(self.cfg.estimator),
                                min_samples=1, ghost_payload=ghost_payload,
                                lrp_gate=lrp_gate,
                                **self._unknown_kwargs())
                spatial_info = None
                if bool(getattr(self.cfg, "use_spatial", False)):
                    try:
                        from .outputs import spatial as SP
                        # 网格要罩住不确定椭圆：固定 ±6 m 的默认网格会让 1.96σ≈14 m 的
                        # 协方差把整张图都判成"危险"，M(x) 全空。
                        _env = SP.prediction_envelope(batches)
                        _half = max(float(self.cfg.spatial_half_m),
                                    float(_env.get("major_m") or 0.0) * 1.2,
                                    float(self.cfg.spatial_res_m))
                        spatial_info = SP.evaluate_spatial(
                            ctx, batches, params,
                            half_m=float(_half),
                            res_m=float(self.cfg.spatial_res_m),
                            epsilon=eps,
                            horizon_s=float(self.cfg.horizon_s),
                            dt=min(0.2, float(self.cfg.dt_pred)),
                            samples_per_mode=1,     # 场地形默认 1 样本，控制成本
                            max_cells=int(self.cfg.spatial_max_cells),
                            visualization={"source": "runner",
                                           "half_expanded_from": float(self.cfg.spatial_half_m)})
                    except Exception as exc:  # noqa: BLE001
                        spatial_info = {"status": "unavailable",
                                        "reason": "spatial_failed:%r" % (exc,)}
                # T4 的证据：本帧若存在到期预测，就把已兑现 min-FDE 记进历史
                _pe_now = self._pred_errors_at(ctx, int(ctx.frame), str(m.name))
                if _pe_now:
                    self._err_hist.setdefault(
                        (str(ctx.dataset), int(ctx.recording_id), str(m.name)),
                        {})[int(ctx.frame)] = float(min(_pe_now.values()))
                kg_info = None
                if bool(self.cfg.use_kg):
                    # ε 在整条 recording 上累计收紧（关键帧 KG 事件的"状态写回"）：
                    # 单窗口各自从 0.05 起算会让收紧永远停在第一帧的 0.003。
                    _kg_key = (str(win.dataset), int(win.recording_id), str(m.name))
                    eps, kg_info = self._kg_tighten(
                        ctx, batches, eps, ego_batch=batch,
                        physical_lrp=phys_lrp, method_name=str(m.name),
                        solver_result=res)
                    eps2 = float(eps)
                    # 不再取 min（单向棘轮）：ε 的跨帧状态由 _kg_tighten 内的
                    # 老化+收紧共同决定，这里只记录当前值，让它能随场景回弹。
                    self._kg_eps[_kg_key] = float(eps2)
                    kg_info["epsilon_chain"] = round(self._kg_eps[_kg_key], 6)
                    if eps2 < float(kg_info.get("epsilon_before", eps2)) - 1e-12:
                        res = ACS.solve(ctx, batches, params,
                                        horizon_s=float(self.cfg.horizon_s),
                                        dt=min(0.2, float(self.cfg.dt_pred)),
                                        epsilon=eps2,
                                        samples_per_mode=int(self.cfg.samples_per_mode),
                                estimator=str(self.cfg.estimator),
                                        min_samples=1, ghost_payload=ghost_payload,
                                        lrp_gate=lrp_gate,
                                        **self._unknown_kwargs())
                        kg_info["resolved"] = True
                    else:
                        kg_info["resolved"] = False
                # 建议动作只有一个来源：AvoidabilityResult.to_dict()。
                # 这里原来复制了一份选择逻辑（safe 也取 best_uc），与求解器的
                # 语义分叉——safe 的定义是"无干预即可接受"，必须给 u0。
                _action = res.to_dict().get("action")
                r.risk = {"p_hit0": round(float(res.p_hit0), 6),
                          "a_c": round(float(res.a_c), 6),
                          "a_e": round(float(res.a_e), 6),
                          "action": _action,
                          "aeb": bool(res.aeb), "solver": res.solver_version,
                          "guards": res.diagnostics,
                          "quality_flags": list(res.quality_flags),
                          "phase_reason": res.phase_reason,
                          "lrp_gate": lrp_gate,
                          "degraded": bool(res.quality_flags),
                          "participants": participants,
                          "participant_count": len(participants),
                          "participant_errors": [],
                          "ghost": ({"available": True,
                                     "mass": round(float(ghost_payload.get("total_mass") or 0.0), 6),
                                     "sources": len(ghost_payload.get("hypotheses") or []),
                                     "residual_unknown": ghost_payload.get("residual_unknown"),
                                     "p_merge": ghost_payload.get("p_merge"),
                                     "tau_occ": ghost_payload.get("tau_occ"),
                                     "merge_decision": ghost_payload.get("merge_decision"),
                                     "budget": ghost_payload.get("budget"),
                                     "mass_raw": ghost_payload.get("total_mass_raw"),
                                     "sources_raw": ghost_payload.get("sources_raw"),
                                     "note": ghost_payload.get("note")
                                             or "幽灵作为独立伪参与者进入同一动作的碰撞评估；"
                                                "质量来自 ego p_u 预算"}
                                    if ghost_payload is not None else
                                    {"available": False,
                                     "reason": ghost_error or "no_ghost_hypotheses（几何/遮挡未提供）"}),
                          "epsilon": float(res.epsilon),
                          "epsilon_effective": (res.diagnostics or {}).get("epsilon_effective"),
                          "unknown": {"policy": str(getattr(res, "unknown_policy", "upper_bound")),
                                      "aggregation": str(getattr(res, "unknown_aggregation", "max")),
                                      "scale_by_kind": ((getattr(res, "unknown_evidence", None) or {})
                                                        .get("scale_by_kind")),
                                      "evidence_version": ((getattr(res, "unknown_evidence", None) or {})
                                                           .get("version"))},
                          "spatial": spatial_info,
                          "kg": kg_info}
                # 06 残余风险上界 R（u_e* 下的条件严重度上界），与 MPC 实际轨迹风险分开
                try:
                    r.risk["residual"] = residual_for(res, ctx)
                except Exception as exc:  # noqa: BLE001
                    r.risk["residual"] = {"status": "error", "reason": repr(exc)}
                # 包络外尾部：取危险包络之外的最大单格风险。该质量已经通过 r_u 进
                # P_hit（从而进 R），这里只做对账，不重复加一次。
                try:
                    _sp = spatial_info or {}
                    _rf = _sp.get("risk_field")
                    _mask = ((_sp.get("danger_envelope") or {}).get("mask"))
                    if _rf and _mask is not None and isinstance(r.risk.get("residual"), dict):
                        _a = np.asarray(_rf, dtype=float)
                        _m = np.asarray(_mask, dtype=bool)
                        if _a.shape == _m.shape:
                            if (~_m).any():
                                _tail = float(np.nanmax(_a[~_m]))
                                r.risk["residual"]["envelope_tail"] = {
                                    "max_p_outside": round(_tail, 6),
                                    "n_cells_outside": int((~_m).sum()),
                                    "note": "包络外最大单格风险；该质量已由 r_u 计入 P_hit，"
                                            "因此不再重复加到 R"}
                            else:
                                r.risk["residual"]["envelope_tail"] = {
                                    "max_p_outside": None, "n_cells_outside": 0,
                                    "reason": "no_cell_outside_envelope：整张网格都在危险包络内"}
                except Exception:  # noqa: BLE001
                    pass
                r.phase = res.phase
                res_keep = res
                forecast_prior, forecast_pid, lrp_err = self._lrp_forecast(
                    ctx, participants, res)
                if lrp_err:
                    res.warnings.append("lrp_forecast:%s" % lrp_err)
            except Exception as exc:  # noqa: BLE001
                r.status = "error"
                r.reason = "solve_failed:%r" % (exc,)
                return
        r.timing_ms["solve_ms"] = round((_now() - t_solve0) * 1e3, 3)
        if isinstance(r.risk, dict):
            r.risk.setdefault("fps", float(win.fps))
            r.risk.setdefault("t_react", float(params.get("t_react", 0.7)))
            r.risk.setdefault("epsilon", float(eps))

        # ---- GT 标签 / LRP
        if gt.get("censored"):
            r.risk_label = "censored"
            r.reason = gt.get("reason")
        else:
            risk = (gt.get("collision") is True) or (gt.get("min_gap_m") is not None
                                                     and gt["min_gap_m"] < 1.5)
            r.risk_label = "risk" if risk else "no_risk"
            r.collision = bool(gt.get("collision"))
        lrp_gt = _gt_lrp(win, params, float(self.cfg.horizon_s))
        r.lrp = {"gt": lrp_gt.get("frame"), "gt_status": lrp_gt.get("status"),
                 "gt_reason": lrp_gt.get("reason"), "gt_t_s": lrp_gt.get("t_s"),
                 "criterion": None, "criterion_status": "unavailable",
                 "criterion_reason": "single_window：无逐帧序列，用 --use_kg 的序列运行生成",
                 "forecast": None, "forecast_status": "unavailable",
                 "forecast_reason": "single_window_no_forecast",
                 "executable": None, "executable_status": "unavailable",
                 "executable_reason": "single_window_no_probe"}
        # 物理 LRP：优先复用 KG 之前已经算好的结果；基线方法在这里补算。
        if phys_lrp is None and batch is not None:
            try:
                from .outputs import physical_lrp as PL
                lp = dict(batches or {})
                lp[int(ctx.ego_id)] = batch
                phys_lrp = PL.compute(ctx, lp, a_max=float(params.get("a_max_mps2", 6.0)),
                                      t_delay=float(params.get("t_delay_s", 0.3)),
                                      dt=float(self.cfg.dt_pred))
            except Exception as exc:  # noqa: BLE001
                phys_lrp = {"status": "error", "reason": repr(exc)}
        if phys_lrp is not None:
            r.lrp["physical"] = phys_lrp
            if isinstance(r.risk, dict):
                r.risk["physical_lrp"] = {
                    "probability": phys_lrp.get("lrp_probability"),
                    "earliest_s": phys_lrp.get("earliest_s"),
                    "method": phys_lrp.get("method")}
        if forecast_prior is not None:
            from .outputs import lrp as LRPM
            fc = LRPM._as_forecast(forecast_prior)
            r.lrp.update({
                "forecast": fc.get("p50"),
                "forecast_status": fc.get("status"),
                "forecast_reason": fc.get("reason"),
                "forecast_p10": fc.get("p10"),
                "forecast_p50": fc.get("p50"),
                "forecast_p90": fc.get("p90"),
                "forecast_resid": fc.get("resid"),
                "forecast_confidence": fc.get("confidence"),
                "forecast_execution": fc.get("execution"),
                "forecast_quantile_source": fc.get("quantile_source"),
                "forecast_pair": forecast_pid})
        # 退路：a_req 历史拟合弃权（跟车/无逼近段）时，用 02 预测轨迹的越界时刻分布
        # 给 p10/p50/p90——这就是图 04 的"LRP 分布窗口"，不再恒为空。
        # 单位统一成"帧"，与 criterion_lrp / apply_lrp_correction 同口径。
        if (r.lrp or {}).get("forecast_status") != "ok":
            _phys = (r.lrp or {}).get("physical") or {}
            _q = _phys.get("crossing_time") or {}
            if _q.get("p50") is not None:
                _fps = float(ctx.fps)
                _base = int(ctx.frame)
                _p10 = round(_base + float(_q["p10"]) * _fps, 3)
                _p50 = round(_base + float(_q["p50"]) * _fps, 3)
                _p90 = round(_base + float(_q["p90"]) * _fps, 3)
                r.lrp.update({
                    "forecast": _p50, "forecast_status": "ok_physical_distribution",
                    "forecast_reason": None,
                    "forecast_p10": _p10, "forecast_p50": _p50, "forecast_p90": _p90,
                    "forecast_confidence": _phys.get("lrp_probability"),
                    "forecast_source": "physical_lrp_distribution",
                    "forecast_quantile_source": "mode_pair_distribution",
                    "forecast_t_s": {"p10": _q["p10"], "p50": _q["p50"],
                                     "p90": _q["p90"]},
                    "forecast_execution": {
                        "quantile": "p10", "frame": _p10, "t_s": _q["p10"],
                        "note": "由预测轨迹越界分布给出（a_req 拟合弃权时的退路）"}})
        if m.kind == "main" and bool(self.cfg.use_kg):
            r.lrp["criterion"] = None
            r.lrp["criterion_status"] = "unavailable"
            r.lrp["criterion_reason"] = "use_kg 的单窗口只接 ε 收紧；criterion LRP 仍需要逐帧序列"
        # ---- 控制（显式 use_mpc；cv/ca/gnn 都可做闭环对照）
        if bool(self.cfg.use_mpc):
            r.control = self._control_metrics(win, params, m,
                                              physical_lrp=(r.lrp or {}).get("physical"))
            exl = (r.control or {}).get("executable_lrp") or {}
            if exl:
                r.lrp["executable"] = exl.get("executable_lrp")
                r.lrp["executable_status"] = exl.get("status")
                r.lrp["executable_reason"] = exl.get("reason")
                r.lrp["executable_mode"] = exl.get("mode")
                r.lrp["executable_attempts"] = len(exl.get("attempts") or [])
        else:
            r.control = {"available": False, "reason": "use_mpc=false"}
        # 06 置信度：预测概率 × 附着余量（没有闭环就没有附着测量，附着项按 1）
        if isinstance(r.risk, dict):
            _prob = (r.lrp or {}).get("forecast_confidence")
            _src = ((r.lrp or {}).get("forecast_source")
                    or "forecast_confidence")
            if _prob is None:
                _phys = r.risk.get("physical_lrp") or {}
                _prob = _phys.get("probability")
                _src = "physical_lrp_probability"
            _util = (r.control.get("friction_p95")
                     if isinstance(r.control, dict) and r.control.get("available") else None)
            r.risk["confidence"] = confidence_view(_prob, _util, source=_src)

    def _lrp_forecast(self, ctx, participants, res) -> tuple:
        """用在线历史 a_req 曲线给最相关参与者做 LRP forecast（p10/p50/p90）。"""
        try:
            from lrp_forecast import forecast_lrp
            from .outputs.lrp import ContextSource
        except Exception as exc:  # noqa: BLE001
            return None, None, repr(exc)
        src = ContextSource(ctx)
        per = getattr(res, "per_participant", {}) or {}
        ordered = sorted([int(p) for p in participants],
                         key=lambda p: -float(per.get(int(p), 0.0)))
        last = None
        for pid in ordered:
            try:
                fc = forecast_lrp(src, (int(ctx.ego_id), int(pid)),
                                  int(ctx.frame), frames=src.frames(), window=5)
            except Exception as exc:  # noqa: BLE001
                last = (None, int(pid), repr(exc))
                continue
            last = (fc, int(pid), None)
            if not fc.get("abstain"):
                return fc, int(pid), None
        if last is not None:
            return last
        return None, None, "no_participant_for_lrp_forecast"

    def _kg_sequence(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """多窗口 KG 校正：逐帧重预测 → Stage 5 pipeline（corrector+ε+重求解）。

        单窗口没有已兑现误差，走 `_kg_tighten`；这里仅在 use_kg 且同一
        dataset/recording/method 至少 3 帧时运行。代价是逐帧重预测/重求解，
        只在用户显式开启 KG 的多帧实验里发生。
        """
        if not bool(self.cfg.use_kg):
            return {}
        from . import levelx_adapter as LA
        from .kg_correction import pipeline as KGP
        from .solver import action_conditioned_solver as ACS
        methods = {m.name: m for m in self.cfg.methods}
        groups: Dict[tuple, List[Dict[str, Any]]] = {}
        for r in rows:
            if r.get("status") != "ok":
                continue
            m = methods.get(str(r.get("method")))
            if m is None or m.predictor not in ("cv", "ca", "gnn_multimodal", "v8_graph_gru"):
                continue
            groups.setdefault((str(r.get("dataset")), str(r.get("method")),
                               int(r.get("recording_id", -1))), []).append(r)
        out: Dict[str, Any] = {}
        for (ds, method_name, rid), rs in groups.items():
            if len(rs) < 3:
                continue
            rs = sorted(rs, key=lambda x: int(x.get("frame", 0)))
            m = methods[method_name]
            ego = row_ego_id(rs[0])
            if ego < 0:
                continue
            data_dir = self.resolve_dir(next(d for d in self.cfg.datasets
                                             if d.name == ds))
            predictor = None
            if m.predictor in ("gnn_multimodal", "v8_graph_gru"):
                if not m.checkpoint or not os.path.isfile(m.checkpoint):
                    out["%s/%s/r%d" % (ds, method_name, rid)] = {
                        "status": "unavailable", "reason": "checkpoint_missing"}
                    continue
                from .prediction import calibration as CAL
                from .prediction.predictor import Predictor
                cal = (CAL.load(m.calibration)
                       if m.calibration and os.path.isfile(m.calibration) else None)
                if m.predictor == "v8_graph_gru":
                    from .prediction.predictor_v8 import PredictorV8
                    predictor = PredictorV8(checkpoint_path=m.checkpoint,
                                            horizon_s=float(self.cfg.horizon_s),
                                            dt=float(self.cfg.dt_pred),
                                            max_hist=int(self.cfg.history_frames),
                                            calibration=cal)
                else:
                    predictor = Predictor(checkpoint_path=m.checkpoint, calibration=cal,
                                          horizon_s=float(self.cfg.horizon_s),
                                          dt=float(self.cfg.dt_pred),
                                          max_hist=int(self.cfg.history_frames))
            wins, preds = [], {}
            ok = True
            fixed_ids = None
            for r in rs:
                f = int(r["frame"])
                try:
                    w = LA.build_window(ds, rid, f, ego,
                                        history_frames=int(self.cfg.history_frames),
                                        future_frames=int(round(
                                            float(self.cfg.horizon_s) * 25.0)),
                                        data_dir=data_dir, config=self.config_avf(),
                                        require_future=False)
                    c = w.online_context()
                    # 序列路径也要带遮挡上下文，否则 T3（occlude/reveal）在 KG 序列里
                    # 永远没有 occluder 节点；逐窗口路径已经在 _kg_tighten 里补过。
                    if str(getattr(self.cfg, "occlusion", "none")) not in ("none", ""):
                        try:
                            from .occlusion_geometry import infer_occlusion
                            w = dataclasses.replace(w, occlusion=infer_occlusion(c))
                            c = w.online_context()
                        except Exception:  # noqa: BLE001
                            pass
                    if fixed_ids is None:
                        fixed_ids = self._participant_ids(c)
                        if not fixed_ids:
                            ok = False
                            break
                    # 固定首帧参与者集合：否则逐帧最近邻会换 id，corrector 的
                    # 已兑现误差永远凑不够同一 agent 的样本。
                    ids = [int(p) for p in fixed_ids
                           if (c.tracks.get(int(p)) or {}).get(int(c.frame)) is not None]
                    if not ids:
                        ok = False
                        break
                    preds[f] = {int(p): self._predict_participant(
                        c, int(p), m, predictor=predictor) for p in ids}
                    wins.append(w)
                except Exception as exc:  # noqa: BLE001
                    ok = False
                    out["%s/%s/r%d" % (ds, method_name, rid)] = {
                        "status": "unavailable", "reason": repr(exc)}
                    break
            if not ok:
                continue
            params = dict(self.cfg.dynamics)
            params.setdefault("lateral_clearance_margin_m", 0.2)

            def solve_fn(c, b, eps):
                return ACS.solve(c, b, params,
                                 horizon_s=float(self.cfg.horizon_s),
                                 dt=min(0.2, float(self.cfg.dt_pred)),
                                 epsilon=eps,
                                 samples_per_mode=int(self.cfg.samples_per_mode),
                                estimator=str(self.cfg.estimator),
                                 **self._unknown_kwargs(),
                                 min_samples=1)
            try:
                kg = KGP.run(wins, preds, solve_fn=solve_fn, params=params,
                             base_epsilon=float(self.cfg.epsilon),
                             corrector_config={
                                 "min_evidence": int(self.cfg.kg_min_evidence),
                                 "min_per_mode": int(self.cfg.kg_min_per_mode)})
            except Exception as exc:  # noqa: BLE001
                out["%s/%s/r%d" % (ds, method_name, rid)] = {
                    "status": "unavailable", "reason": "kg_sequence_failed:%r" % (exc,)}
                continue
            by_frame = {int(x["frame"]): x for x in kg["records"]}
            for r in rs:
                rec = by_frame.get(int(r["frame"]))
                if rec is None:
                    continue
                r["phase"] = rec.get("phase")
                risk = r.setdefault("risk", {})
                for k in ("p_hit0", "a_c", "a_e"):
                    if rec.get(k) is not None:
                        risk[k] = round(float(rec[k]), 6)
                # action 与 phase 必须同源（见 pipeline 里的说明）
                if rec.get("action") is not None:
                    risk["action"] = rec["action"]
                risk["epsilon"] = float(rec["epsilon"]["epsilon_after"])
                risk["kg_sequence"] = {
                    "events": int(rec.get("n_events") or 0),
                    "epsilon_before": rec["epsilon"]["epsilon_before"],
                    "epsilon_after": rec["epsilon"]["epsilon_after"],
                    "corrections_available": sum(
                        1 for v in (rec.get("corrections") or {}).values()
                        if v.get("status") == "ok"),
                    "source": "solver_after_correction"}
            _etype: Dict[str, int] = {}
            for _e in kg.get("events") or []:
                _etype[str(_e.get("type"))] = _etype.get(str(_e.get("type")), 0) + 1
            _ncorr = sum(1 for rec in kg["records"]
                         for v in (rec.get("corrections") or {}).values()
                         if v.get("status") == "ok")
            _ncorr_abstain = sum(1 for rec in kg["records"]
                                 for v in (rec.get("corrections") or {}).values()
                                 if v.get("status") == "abstain")
            out["%s/%s/r%d" % (ds, method_name, rid)] = {
                "status": "ok", "n_frames": len(kg["records"]),
                "events": len(kg["events"]), "event_types": _etype,
                "epsilon_final": kg["epsilon_final"],
                "guards": kg["guards"],
                "corrector": {"min_evidence": int(self.cfg.kg_min_evidence),
                              "min_per_mode": int(self.cfg.kg_min_per_mode),
                              "n_corrections": _ncorr,
                              "n_abstain": _ncorr_abstain,
                              "frames_with_corrections": sum(
                                  1 for rec in kg["records"]
                                  if any(v.get("status") == "ok"
                                         for v in (rec.get("corrections") or {}).values()))},
                "evidence_stats": {k: {kk: v.get(kk) for kk in ("n", "resid")}
                                   for k, v in kg["evidence_stats"].items()}}
        return out

    def _temporal_sequences(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """把同一 dataset/method/recording 的多窗口按帧聚合成时间序列。

        `--frames N --stride 1` 即为连续帧；默认 stride 60 时是稀疏采样。
        criterion_lrp/WCS/TAI 由 `outputs.temporal.evaluate_sequence` 计算，
        逐窗口的 `series` 也写入，供前端画时间线；单窗口仍 unavailable。
        """
        from types import SimpleNamespace
        from .outputs import temporal as TP
        groups: Dict[tuple, List[Dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault((str(r.get("dataset")), str(r.get("method")),
                               int(r.get("recording_id", -1))), []).append(r)
        out: Dict[str, Any] = {}
        for (ds, method, rid), rs in groups.items():
            if len(rs) < 2:
                continue
            rs = sorted(rs, key=lambda x: int(x.get("frame", 0)))
            risk0 = rs[0].get("risk") or {}
            fps = float(risk0.get("fps") or 25.0)
            t_r = float(risk0.get("t_react") or 0.7)
            eps = float(risk0.get("epsilon") or self.cfg.epsilon)
            series = []
            for r in rs:
                k = r.get("risk") or {}
                if k.get("p_hit0") is None:
                    continue
                series.append((int(r["frame"]), SimpleNamespace(
                    p_hit0=float(k.get("p_hit0") or 0.0),
                    a_c=float(k.get("a_c") or 0.0),
                    a_e=float(k.get("a_e") or 0.0),
                    phase=str(r.get("phase") or "occurrence"),
                    aeb=bool(k.get("aeb")),
                    quality_flags=list(k.get("quality_flags") or []))))
            if len(series) < 2:
                continue
            tp = TP.evaluate_sequence(series, fps=fps, t_react=t_r, epsilon=eps)
            tp["sparse"] = any((series[i + 1][0] - series[i][0]) > 1
                               for i in range(len(series) - 1))
            tp["dataset"] = ds
            tp["method"] = method
            tp["recording_id"] = rid
            # 04 M(x)：把同一序列各窗口的空间网格按世界坐标对齐后取“最晚可避帧”。
            spatials = [(r.get("risk") or {}).get("spatial") for r in rs]
            spatials = [s for s in spatials if s and s.get("status") in ("ok", "partial")]
            if len(spatials) >= 2:
                try:
                    from .outputs import spatial as SP
                    tp["spatial_temporal"] = SP.temporal_max_grid(
                        spatials, epsilon=eps, align=True)
                    for r in rs:
                        (r.setdefault("risk", {}))["spatial_temporal"] = tp["spatial_temporal"]
                except Exception as exc:  # noqa: BLE001
                    tp["spatial_temporal"] = {"status": "unavailable", "reason": repr(exc)}
            # KG 的 LRP 校正：用 occurrence 之后已知的兑现误差校正后续帧（只改 post-hoc 视图）
            try:
                tp["lrp_correction"] = apply_lrp_correction(rs, tp)
            except Exception as exc:  # noqa: BLE001
                tp["lrp_correction"] = {"status": "error", "reason": repr(exc)}
            out["%s/%s/r%d" % (ds, method, rid)] = tp
            for idx, r in enumerate(rs):
                r["series"] = tp["series"]
                lrp = r.setdefault("lrp", {})
                lrp["sequence_criterion"] = tp.get("criterion_lrp")
                lrp["sequence_wcs"] = tp.get("wcs")
                lrp["sequence_tai"] = tp.get("tai")
                lrp["sequence_status"] = tp.get("status")
                # criterion 是组级量：只写到最后一行，避免 metrics 按窗口重复计数。
                if idx == len(rs) - 1:
                    lrp["criterion"] = tp.get("criterion_lrp")
                    lrp["criterion_status"] = tp.get("criterion_lrp_status")
                    lrp["criterion_reason"] = tp.get("criterion_lrp_reason")
                    lrp["wcs"] = tp.get("wcs")
                    lrp["wcs_status"] = tp.get("wcs_status")
                    lrp["tai"] = tp.get("tai")
                    lrp["tai_status"] = tp.get("tai_status")
        return out

    def _bev_payload(self, win, batch) -> Dict[str, Any]:
        """给前端的 2D BEV 摘要：历史、参与者、K 模态、幽灵（不含大数组）。"""
        ctx = win.online_context()
        ego = int(ctx.ego_id)
        ego_hist = [[round(st.position[0], 3), round(st.position[1], 3)]
                    for f, st in sorted((ctx.tracks.get(ego) or {}).items())]
        parts = {}
        for tid, tr in ctx.tracks.items():
            st = tr.get(int(ctx.frame))
            if st is None:
                continue
            parts[str(int(tid))] = {
                "pos": [round(st.position[0], 3), round(st.position[1], 3)],
                "vel": [round(st.velocity[0], 3), round(st.velocity[1], 3)],
                "dims": [float(x) for x in st.dimensions], "cls": str(st.cls),
                "is_ego": bool(int(tid) == ego)}
        modes, ghosts = [], []
        if batch is not None:
            for m in batch.modes:
                modes.append({"mode_id": int(m.mode_id), "prob": round(float(m.prob), 6),
                              "sigma_m": round(float(m.sigma_m), 4),
                              "cov_xy": m.to_dict().get("cov_xy"),
                              # 逐步协方差剖面（前端画逐帧 95% 走廊用；无 cov 头时为空）
                              "cov_profile": ((getattr(m, "meta", {}) or {})
                                              .get("cov_profile")),
                              "corridor95_m": round(float(1.96 * m.sigma_m), 4),
                              "xy": [[round(float(x), 3), round(float(z), 3)]
                                     for x, z in m.xy]})
        if str(getattr(self.cfg, "occlusion", "none")) != "none":
            try:
                from .prediction import ghosts as GH
                occ = self._occlusion_spec(ctx)
                if occ is None:
                    raise RuntimeError("occlusion disabled")
                gs = GH.generate(ctx, occ, horizon_s=float(self.cfg.horizon_s),
                                 dt=float(self.cfg.dt_pred))
                for h in gs.hypotheses:
                    ghosts.append({"ghost_id": h.ghost_id, "source_id": h.source_id,
                                   "prob": round(float(h.prob), 6),
                                   "xy": [[round(float(x), 3), round(float(z), 3)]
                                          for x, z in h.xy]})
            except Exception:  # noqa: BLE001
                ghosts = []
        context_graph = None
        try:
            from .prediction import graph_builder as GB
            context_graph = GB.build_context_graph(ctx)
        except Exception:  # noqa: BLE001
            context_graph = None
        return {"ego_id": ego, "ego_history": ego_hist, "participants": parts,
                "modes": modes, "ghosts": ghosts, "context_graph": context_graph,
                "p_unknown": None if batch is None else round(float(batch.p_unknown), 6),
                "frame": int(ctx.frame), "fps": float(ctx.fps),
                "note": "世界坐标 (x,z)，米；透明度只影响前端显示"}

    def _nearest_agents(self, ctx, n: int) -> List[int]:
        ego = ctx.tracks.get(int(ctx.ego_id), {}).get(int(ctx.frame))
        cands = []
        for tid, tr in ctx.tracks.items():
            st = tr.get(int(ctx.frame))
            if st is None or int(tid) == int(ctx.ego_id):
                continue
            d = math.hypot(st.position[0] - (ego.position[0] if ego else 0.0),
                           st.position[1] - (ego.position[1] if ego else 0.0))
            cands.append((d, int(tid)))
        return [t for _, t in sorted(cands)[:int(n)]]

    def _occlusion_spec(self, ctx):
        """在线遮挡：显式 spec 优先；否则用 lane graph + 动态 OBB 规则推断。"""
        if str(getattr(self.cfg, "occlusion", "none")) in ("none", ""):
            return None
        occ = getattr(ctx, "occlusion", None)
        if occ is not None and str(getattr(occ, "status", "none")) not in ("none", "unavailable"):
            return occ
        try:
            from .occlusion_geometry import infer_occlusion
            return infer_occlusion(ctx)
        except Exception:  # noqa: BLE001
            from .scene_contract import OcclusionSpec
            return OcclusionSpec(status="unavailable", source="geometry_rule",
                                 note="occlusion_inference_failed")

    def _register_pred_targets(self, win, m, ctx, batches, ego_batch) -> None:
        """把本帧预测的末点登记到 target 帧，供该帧 KG 计算已兑现 FDE。"""
        h = int(round(float(self.cfg.horizon_s) / max(1e-6, float(self.cfg.dt_pred))))
        if h <= 0:
            return
        target = int(ctx.frame) + h
        rec: Dict[int, List[List[float]]] = {}
        for pid, b in (batches or {}).items():
            pts = [list(mode.xy[-1]) for mode in getattr(b, "modes", []) if mode.xy]
            if pts:
                rec[int(pid)] = pts
        if ego_batch is not None:
            pts = [list(mode.xy[-1]) for mode in getattr(ego_batch, "modes", []) if mode.xy]
            if pts:
                rec[int(ctx.ego_id)] = pts
        if not rec:
            return
        key = (str(win.dataset), int(win.recording_id), str(m.name), int(target))
        self._pred_targets[key] = rec
        if len(self._pred_targets) > 256:      # 有界：只保留最近若干目标帧
            self._pred_targets.pop(next(iter(self._pred_targets)))

    def _lrp_gate(self, ctx, phys_lrp, method_name: str):
        """物理 LRP 边界的"持久性"判定——知识图谱的第二条判据通道。

        接触概率 p_hit0 回答"会不会碰"，物理制动边界回答"现在踩刹车还来不来得及"。
        两者独立：p_hit0 可以因为模态质量分散而很小，同时边界已经被越过。这里把逐帧
        的 LRP 概率写进跨帧历史，只有近 w 个采样帧里至少 k 帧越过 τ 才否决 safe，
        避免单帧抖动把判据推翻（持久性是图相对单帧阈值的唯一增量）。
        """
        if not bool(getattr(self.cfg, "use_lrp_gate", False)):
            return None
        if not isinstance(phys_lrp, dict) or phys_lrp.get("status") != "ok":
            return None
        # 用越界的**模态质量**而不是"存在任一越界模态对"：后者只等价于
        # "25 个模态对里有一个成立"，把预测器几乎不支持的边缘模态也当成威胁，
        # 是边界通道误报的主要来源。车道感知口径下横向不重叠的对向/邻道车
        # 已被排除，概率质量不再被跨隔离带的对向车主导，可以直接用。
        prob = phys_lrp.get("lrp_probability")
        if bool(getattr(self.cfg, "lrp_gate_lane_aware", True)) and prob is None:
            prob = phys_lrp.get("lrp_any")
        if prob is None:
            return None
        key = (str(ctx.dataset), int(ctx.recording_id), str(method_name))
        hist = self._lrp_hist.setdefault(key, {})
        frame = int(ctx.frame)
        hist[frame] = float(prob)
        tau = float(getattr(self.cfg, "lrp_gate_tau", 0.05))
        k = int(getattr(self.cfg, "lrp_gate_k", 2))
        w = max(1, int(getattr(self.cfg, "lrp_gate_window", 3)))
        frames = sorted(f for f in hist if f <= frame)[-w:]
        hits = sum(1 for f in frames if hist[f] > tau)
        return {"block": bool(hits >= k), "hits": int(hits), "window": len(frames),
                "tau": tau, "probability": float(prob),
                "earliest_s": phys_lrp.get("earliest_s")}

    def _pred_errors_at(self, ctx, frame: int, method_name: str):
        """该帧已兑现的 min-FDE（预测在 frame-h 做出）。没有对应预测就返回 None。"""
        key = (str(ctx.dataset), int(ctx.recording_id), str(method_name), int(frame))
        rec = self._pred_targets.get(key)
        if not rec:
            return None
        out = {}
        for pid, pts in rec.items():
            st = (ctx.tracks.get(int(pid)) or {}).get(int(frame))
            if st is None or not pts:
                continue
            d = min(math.hypot(float(p[0]) - float(st.position[0]),
                               float(p[1]) - float(st.position[1])) for p in pts)
            out[int(pid)] = round(float(d), 4)
        return out or None

    def _kg_tighten(self, ctx, batches, base_eps: float, ego_batch=None,
                    physical_lrp=None, method_name: str = "",
                    solver_result=None) -> tuple:
        """单窗口 KG：事件 + 物理 LRP 只收紧 ε。"""
        try:
            from .kg_correction import epsilon as EPS, events as EV
            from .kg_correction import temporal_kg as TKG
        except Exception as exc:  # noqa: BLE001
            return base_eps, {"available": False, "reason": repr(exc)}
        # 快照按"生成它的那一帧"缓存。以前每帧都把最近 5 帧重建一遍，其中只有
        # 当前帧带预测与 solver 结果，于是差分是在"当前帧的 solver 级相态"与
        # "历史帧的运动学代理相态"之间做——边生灭里混进了口径差。现在每帧的
        # 快照在它自己那一帧就建好（预测、可达性、solver 相态都齐），差分只比较
        # 同一口径的量。
        _skey = (str(ctx.dataset), int(ctx.recording_id), str(method_name))
        _store = self._kg_snaps.setdefault(_skey, {})
        use_occ = str(getattr(self.cfg, "occlusion", "none")) not in ("none", "")
        # 遮挡上下文必须逐帧进快照：窗口自带的 occlusion 默认是空 spec，
        # 不补的话 T3（occlude/reveal）永远不触发（occluder 节点根本不存在）。
        _cur = TKG.build_snapshot(
            dataclasses.replace(ctx, occlusion=self._occlusion_spec(ctx)) if use_occ else ctx,
            prediction=batches, solver_result=solver_result,
            lrp=physical_lrp,
            pred_error=self._pred_errors_at(ctx, int(ctx.frame), method_name))
        _store[int(ctx.frame)] = _cur
        for _f in sorted(_store):
            if _f < int(ctx.frame) - 12:
                _store.pop(_f, None)
        snaps = [_store[f] for f in sorted(_store) if int(f) <= int(ctx.frame)][-5:]
        _errs = self._err_hist.get(
            (str(ctx.dataset), int(ctx.recording_id), str(method_name)), {})
        _forecasts = [{"frame": int(f), "resid": float(v)}
                      for f, v in sorted(_errs.items()) if int(f) <= int(ctx.frame)]
        # T4：已兑现误差序列的突变（resid_jump）。没有到期预测时传 None，不编造。
        events = EV.derive_events(snaps, int(ctx.frame),
                                  forecasts=_forecasts or None)
        # 证据老化：把上一帧遗留的收紧按时间常数回弹，再施加本帧事件。
        # 没有这一项，ε 是单向棘轮，几帧内必然坐死在 floor。
        pol = EPS.apply(base_eps, events,
                        epsilon_base=float(self.cfg.epsilon),
                        dt_s=(1.0 / float(getattr(ctx, "fps", 25.0) or 25.0)))
        eps_after = float(pol["epsilon_after"])
        phys = physical_lrp
        if phys is None and ego_batch is not None:
            try:
                from .outputs import physical_lrp as PL
                lp = dict(batches or {})
                lp[int(ctx.ego_id)] = ego_batch
                phys = PL.compute(ctx, lp, a_max=6.0, t_delay=0.3,
                                  dt=float(self.cfg.dt_pred))
            except Exception:  # noqa: BLE001
                phys = None
        if phys is not None:
            try:
                p_lrp = float(phys.get("lrp_probability") or 0.0)
                # 物理 LRP 越界概率越高，ε 只收紧不放宽；但必须守住 ε 下界，
                # 否则跨窗口累计时每帧乘 0.8 会一路掉到 0，任何 p_hit0>0 都判 occurrence。
                _floor = float((getattr(EPS, "DEFAULT_POLICY", {}) or {}).get(
                    "epsilon_floor", 0.01))
                # 必须锚在**策略基线**上，不能锚在上一帧的运行值：
                # 写成 base_eps*(1−0.2·p_lrp) 时 base_eps 是逐帧递减的运行 ε，
                # 等价于每帧乘一个 <1 的常数 → 几何倒计时，与场景是否危险无关
                # （实测四个数据集的 ε 轨迹逐点重合，且 events≡0 时仍在下降）。
                _cap = float(self.cfg.epsilon) * (1.0 - 0.2 * min(1.0, p_lrp))
                eps_after = max(_floor, min(eps_after, _cap))
            except Exception:  # noqa: BLE001
                pass
        _last = snaps[-1] if snaps else {}
        _edges = list((_last.get("edges") or {}).values())
        _kinds = {}
        for _e in _edges:
            _kinds[str(_e.get("kind"))] = _kinds.get(str(_e.get("kind")), 0) + 1
        info = {"available": True,
                "events": len(events),
                "event_types": [e.get("type") for e in events][:8],
                "edges_by_kind": _kinds,
                "edges_with_lrp": sum(1 for e in _edges if e.get("lrp_s") is not None),
                "edges_with_pred_error": sum(1 for e in _edges
                                             if e.get("pred_error") is not None),
                "nodes_with_pred_error": sum(1 for n in (_last.get("nodes") or {}).values()
                                             if n.get("pred_error") is not None),
                "region_nodes": sum(1 for n in (_last.get("nodes") or {}).values()
                                    if n.get("type") == "region"),
                "event_families": [e.get("family") for e in events][:8],
                "level_changes": [{"from": e.get("from"), "to": e.get("to")}
                                  for e in events if e.get("type") in
                                  ("edge_birth", "escalation", "deescalation",
                                   "edge_death", "zone_cross")][:8],
                "epsilon_before": pol["epsilon_before"],
                "epsilon_after": round(eps_after, 8),
                "only_tighten": eps_after <= float(pol["epsilon_before"]) + 1e-12,
                "physical_lrp": ({"probability": phys.get("lrp_probability"),
                                  "earliest_s": phys.get("earliest_s"),
                                  "method": phys.get("method")} if phys else None),
                "phase_source": "solver_only",
                "corrector": "not_applied_single_window（无 25 帧已兑现误差）",
                "frames": [int(s.get("frame", -1)) for s in snaps]}
        return float(eps_after), info

    def _threshold_baseline(self, kind: str, win, params) -> tuple:
        # 只用在线上下文；阈值基线不能借 future_ground_truth 取对象集合。
        from .solver.primitives import obb_gap
        ctx = win.online_context()
        ego = ctx.tracks[int(ctx.ego_id)][int(ctx.frame)]
        others = [(tid, tr) for tid, tr in ctx.tracks.items()
                  if int(tid) != int(ctx.ego_id)]
        min_gap, ttc, thw = None, None, None
        speed = math.hypot(*ego.velocity)
        for tid, tr in others:
            o = tr.get(int(ctx.frame))
            if o is None:
                continue
            d = math.hypot(o.position[0] - ego.position[0], o.position[1] - ego.position[1])
            gap = obb_gap(ego.position, float(ego.yaw), ego.dimensions,
                          o.position, float(o.yaw), o.dimensions)
            min_gap = gap if min_gap is None else min(min_gap, gap)
            rvx = ego.velocity[0] - o.velocity[0]
            rvz = ego.velocity[1] - o.velocity[1]
            closing = max(1e-6, rvx * (o.position[0] - ego.position[0]) + rvz * (o.position[1] - ego.position[1]))
            closing /= max(1e-6, d)
            if closing > 1e-3:
                t = max(0.0, gap) / closing
                ttc = t if ttc is None else min(ttc, t)
            if speed > 1e-3:
                th = max(0.0, gap) / speed
                thw = th if thw is None else min(thw, th)
        if kind == "ttc":
            if ttc is None:
                phase, reason = "safe", "no_closing_agent"
            elif ttc <= float(params.get("t_react", 0.7)):
                phase = "occurrence"
            elif ttc <= 2 * float(params.get("t_react", 0.7)):
                phase = "danger"
            elif ttc <= float(self.cfg.horizon_s):
                phase = "warning"
            else:
                phase = "safe"
            risk = {"ttc_s": None if ttc is None else round(ttc, 4), "phase_rule": "ttc"}
        elif kind == "thw":
            if thw is None:
                phase = "safe"
            elif thw <= 1.0:
                phase, = ("warning",) if False else ("danger",)
            elif thw <= 2.0:
                phase = "warning"
            else:
                phase = "safe"
            risk = {"thw_s": None if thw is None else round(thw, 4), "phase_rule": "thw"}
        else:
            if min_gap is None:
                phase = "safe"
            elif min_gap < 0:
                phase = "impact"
            elif min_gap < 2.0:
                phase = "danger"
            elif min_gap < 5.0:
                phase = "warning"
            else:
                phase = "safe"
            risk = {"min_gap_m": None if min_gap is None else round(min_gap, 4),
                    "phase_rule": "gap"}
        return risk, phase

    def _legacy_baseline(self, win, params) -> tuple:
        from .solver import compat as CP
        ctx = win.online_context()
        st = ctx.tracks[int(ctx.ego_id)][int(ctx.frame)]
        others = self._nearest_agents(ctx, 1)
        if not others:
            return {"status": "unavailable", "reason": "no_other_agent"}, "safe"
        o = ctx.tracks[int(others[0])][int(ctx.frame)]
        from .solver.primitives import pose_from_xz_yaw
        pa = pose_from_xz_yaw(st.position[0], st.position[1], st.yaw)
        pb = pose_from_xz_yaw(o.position[0], o.position[1], o.yaw)
        try:
            out = CP.solve_pair_both(pa, (st.velocity[0], 0.0, st.velocity[1]),
                                     (0.0, 0.0, 0.0), st.dimensions,
                                     pb, (o.velocity[0], 0.0, o.velocity[1]),
                                     (0.0, 0.0, 0.0), o.dimensions, o.cls,
                                     params=params, horizon_s=float(self.cfg.horizon_s),
                                     dt=0.1)
            legacy = out.get("legacy") or {}
            ac = out.get("action_conditioned") or {}
            return {"legacy": legacy, "action_conditioned": ac,
                    "p_hit0": legacy.get("p_hit0"), "a_c": ac.get("a_c"),
                    "a_e": ac.get("a_e")}, ac.get("phase", "safe")
        except Exception as exc:  # noqa: BLE001
            return {"status": "unavailable", "reason": repr(exc)}, "safe"

    def _control_metrics(self, win, params, m, physical_lrp=None) -> Dict[str, Any]:
        try:
            from . import levelx_adapter as LA
            from .control import controller as CTRL, plant as PLANT
            from .prediction.predictor import Predictor
            from .solver import action_conditioned_solver as ACS
            # 闭环前瞻必须带 data_dir：build_window 在 data_dir=None 时直接 TypeError，
            # 旧实现静默 break，导致闭环退化成单帧、Executable-LRP 永远 not_enough_frames。
            data_dir = self.resolve_dir(next(d for d in self.cfg.datasets
                                             if d.name == win.dataset))
            # 闭环前瞻：默认 2 帧；开 ASM 时至少覆盖 ASM 的统计窗口（10 帧），
            # 否则"窗口内 3 次紧急制动"永远不可能出现，ASM 形同未接。
            look = max(1, int(getattr(self.cfg, "control_lookahead", 2)))
            if bool(self.cfg.use_asm):
                try:
                    from .control.asm import DEFAULT_ASM
                    look = max(look, int(DEFAULT_ASM.get("window", 10)))
                except Exception:  # noqa: BLE001
                    look = max(look, 10)
            ctxs = [win.online_context()]
            seq, seq_errors = [], []
            for k in range(1, look + 1):
                f = int(win.end_frame) + k
                try:
                    seq.append(LA.build_window(win.dataset, win.recording_id, f,
                                               int(win.ego_id),
                                               history_frames=int(self.cfg.history_frames),
                                               future_frames=int(round(self.cfg.horizon_s * win.fps)),
                                               data_dir=data_dir,
                                               config=self.config_avf(),
                                               require_future=False).online_context())
                except Exception as exc:  # noqa: BLE001
                    seq_errors.append({"frame": int(f), "error": repr(exc)})
                    break
            ctxs.extend(seq)
            st = ctxs[0].tracks[int(win.ego_id)][int(win.end_frame)]
            st0 = PLANT.EgoState(x=st.position[0], z=st.position[1],
                                 speed=math.hypot(*st.velocity), yaw=st.yaw,
                                 dims=st.dimensions)
            predictor = None
            if m.predictor in ("gnn_multimodal", "v8_graph_gru"):
                from .prediction import calibration as CAL
                cal = (CAL.load(m.calibration)
                       if m.calibration and os.path.isfile(m.calibration) else None)
                if m.predictor == "v8_graph_gru":
                    from .prediction.predictor_v8 import PredictorV8
                    predictor = PredictorV8(checkpoint_path=m.checkpoint,
                                            horizon_s=float(self.cfg.horizon_s),
                                            dt=float(self.cfg.dt_pred),
                                            max_hist=int(self.cfg.history_frames),
                                            calibration=cal)
                else:
                    predictor = Predictor(checkpoint_path=m.checkpoint, calibration=cal,
                                          horizon_s=float(self.cfg.horizon_s),
                                          dt=float(self.cfg.dt_pred),
                                          max_hist=int(self.cfg.history_frames))

            def predict_fn(c):
                ids = self._participant_ids(c)
                if not ids:
                    raise RuntimeError("no_participant_in_closed_loop")
                return {int(pid): self._predict_participant(c, int(pid), m,
                                                            predictor=predictor)
                        for pid in ids}
            def solve(c, p, eps):
                return ACS.solve(c, p, params, horizon_s=float(self.cfg.horizon_s),
                                 dt=0.2, epsilon=eps,
                                 samples_per_mode=int(self.cfg.samples_per_mode),
                                estimator=str(self.cfg.estimator),
                                 min_samples=1, **self._unknown_kwargs())
            res = CTRL.run_closed_loop(ctxs, int(win.ego_id), st0, params,
                                       cfg={"epsilon": float(self.cfg.epsilon),
                                            "exec_dt": 1.0 / win.fps,
                                            "model_dt": 0.2,
                                            "delay_s": float(getattr(self.cfg, "control_delay_s", 0.0)),
                                            "asm": bool(self.cfg.use_asm)},
                                       predict_fn=predict_fn,
                                       solve_fn=solve, seed=int(self.cfg.seed))
            logs = res["logs"]
            # Executable-LRP：从当前帧向前取候选，在数据集回放副本上跑闭环 probe；
            # 其它参与者由环境真值推进，明确标 offline_ground_truth。
            exl = None
            try:
                from .control import executable_lrp as EXL

                def probe_fn(f):
                    cs = []
                    for j in range(0, 6):
                        try:
                            cs.append(LA.build_window(
                                win.dataset, win.recording_id, int(f) + j,
                                int(win.ego_id),
                                history_frames=int(self.cfg.history_frames),
                                future_frames=int(round(self.cfg.horizon_s * win.fps)),
                                data_dir=data_dir,
                                config=self.config_avf(),
                                require_future=False).online_context())
                        except Exception:  # noqa: BLE001
                            break
                    if len(cs) < 2:
                        return {"success": False, "reason": "not_enough_frames"}
                    st_f = cs[0].tracks[int(win.ego_id)][int(f)]
                    st_f0 = PLANT.EgoState(
                        x=st_f.position[0], z=st_f.position[1],
                        speed=math.hypot(*st_f.velocity), yaw=st_f.yaw,
                        dims=st_f.dimensions)
                    rr = CTRL.run_closed_loop(
                        cs, int(win.ego_id), st_f0, params,
                        cfg={"epsilon": float(self.cfg.epsilon),
                             "exec_dt": 1.0 / win.fps, "model_dt": 0.2,
                             "delay_s": float(getattr(self.cfg, "control_delay_s", 0.0)),
                             "asm": bool(self.cfg.use_asm)},
                        predict_fn=predict_fn, solve_fn=solve,
                        seed=int(self.cfg.seed))
                    return {"success": rr["logs"]["actual_collisions"] == 0,
                            "min_gap_m": rr["logs"]["min_gap_m"],
                            "max_friction_utilization":
                                rr["logs"]["max_friction_utilization"],
                            "reason": None}
                # 判据 LRP 之前的最长回溯：0.5 s（25 fps → 12 帧）。probe 从判据
                # 向前逐帧试，命中即停；只在整段都失败时才付满代价。
                lookback = int(round(0.5 * float(win.fps)))
                cands = list(range(max(0, int(win.end_frame) - lookback),
                                   int(win.end_frame) + 1))
                criterion = int(win.end_frame)
                try:
                    if physical_lrp and physical_lrp.get("earliest_s") is not None:
                        criterion = int(round(int(win.end_frame) +
                                              float(physical_lrp["earliest_s"]) * win.fps))
                except Exception:
                    pass
                cands = [f for f in cands if f <= criterion]
                exl = EXL.probe(criterion, cands, probe_fn,
                                offline_ground_truth=True)
                exl["lookback_frames"] = int(lookback)
            except Exception as exc:  # noqa: BLE001
                exl = {"status": "unavailable", "executable_lrp": None,
                       "reason": "probe_failed:%r" % (exc,)}
            trajectory = []
            for rec in res["records"]:
                s = rec.get("state_after") or {}
                if "x" in s and "z" in s:
                    trajectory.append({"frame": int(rec.get("frame", win.end_frame)),
                                       "x": round(float(s["x"]), 3),
                                       "z": round(float(s["z"]), 3),
                                       "yaw": round(float(s.get("yaw", 0.0)), 4),
                                       "speed": round(float(s.get("speed", 0.0)), 3)})
            cmd = None
            if res["records"]:
                r0 = res["records"][0]
                act = r0.get("action") or {}
                st_after = r0.get("state_after") or {}
                v = max(1e-3, float(st_after.get("speed") or 0.0))
                a_long = float(act.get("a_long") or 0.0)
                y_lat = float(act.get("y_lat") or 0.0)
                dur = max(1e-3, float(act.get("duration") or 1.0))
                # 统一控制量：纵向加速度指令 + 等效前轮转角（由横向位移需求反解）
                a_lat = 2.0 * y_lat / (dur * dur)
                curv = a_lat / (v * v)
                wheelbase = 2.8
                cmd = {"action_id": r0.get("chosen_action_id"),
                       "policy": r0.get("policy"),
                       "aeb": bool(r0.get("aeb")),
                       # 动作里的 a_long 是"制动减速度幅值"（rollout 用 speed - a*dt）；
                       # 控制指令按带符号加速度输出（负=减速），并保留幅值给前端标注。
                       "accel_mps2": round(-a_long, 4),
                       "decel_mps2": round(a_long, 4),
                       "steer_rad": round(math.atan(wheelbase * curv), 5),
                       "curvature_1pm": round(curv, 5),
                       "y_lat_m": round(y_lat, 3),
                       "first_step": r0.get("first_step"),
                       "source": "mpc_first_step_only"}
            _recs = res["records"]
            return {"available": True,
                    # 闭环里 ego 被 plant 状态替换后重新求解，相态可能与开环 risk 不同；
                    # 单独暴露，避免 UI 把两个口径混在一行。
                    "phase": (None if not _recs else _recs[0].get("phase")),
                    "aeb_frames": sum(1 for r in _recs if r.get("aeb")),
                    "max_jerk": logs["max_jerk"],
                    "max_decel": logs["max_abs_accel"],
                    "friction_p95": logs["max_friction_utilization"],
                    "min_gap": logs["min_gap_m"],
                    "trajectory": trajectory, "command": cmd,
                    "lookahead": {"frames": len(ctxs), "errors": seq_errors,
                                  "note": "闭环前瞻窗口数；errors 非空说明前瞻被截断"},
                    "aeb": any(r.get("aeb") for r in res["records"]),
                    "asm": bool(res["asm"]["active"]),
                    "rollback": any(r.get("rollback_reason") for r in res["records"]),
                    "collision": logs["actual_collisions"] > 0,
                    "executable_lrp": exl,
                    "replay_hash": res["replay_hash"]}
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "reason": repr(exc)}

    # ---------------------------------------------------------------- io
    def _load_done(self) -> Dict[str, Any]:
        p = os.path.join(self.run_dir, "manifest.json")
        if not os.path.isfile(p):
            return {}
        try:
            with open(p, encoding="utf-8") as fh:
                m = json.load(fh)
            if m.get("fingerprint") != self.fp:
                return {}
            rows = {}
            for w in m.get("windows", []):
                if w.get("status") != "completed":
                    continue
                for key in w.get("results", []):
                    if key in rows:
                        continue
                    wp = os.path.join(self.run_dir, "windows",
                                      key.replace("::", "__") + ".json")
                    if os.path.isfile(wp):
                        with open(wp, encoding="utf-8") as f:
                            rows[key] = json.load(f)
            return {"completed": [w["window_id"] for w in m.get("windows", [])
                                  if w.get("status") == "completed"],
                    "rows": rows, "errors": m.get("errors", [])}
        except Exception:  # noqa: BLE001
            return {}

    def _write_json(self, path: str, obj: Any) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=2, allow_nan=False, default=str)

    def _write_manifest(self, path, windows, rows, errors, status, cancelled, started):
        by_win: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            wid = r.get("window_id")
            by_win.setdefault(wid, {"window_id": wid, "results": [], "status": "completed"})
            by_win[wid]["results"].append("%s::%s" % (wid, r.get("method")))
        for w in windows:
            if w.window_id in by_win:
                by_win[w.window_id]["spec"] = w.to_dict()
        manifest = {"schema_version": SCHEMA_VERSION, "runner": RUNNER_VERSION,
                    "fingerprint": self.fp, "status": status,
                    "cancelled": bool(cancelled),
                    "config_hash": self.fp, "seed": self.cfg.seed,
                    "started_at": started, "updated_at": _now(),
                    "windows": list(by_win.values()),
                    "errors": errors[-200:],
                    "env": self._env()}
        self._write_json(path, manifest)

    def _env(self) -> Dict[str, Any]:
        import torch
        import avf_config as C
        try:
            acfg = self.config_avf()
            avf_hash = C.config_hash(acfg)
            avf_version = acfg.get("risk_model_version")
        except Exception:  # noqa: BLE001
            avf_hash, avf_version = None, None
        return {"python": sys.version.split()[0], "platform": platform.platform(),
                "torch": torch.__version__, "numpy": np.__version__,
                "git": self._git(), "git_dirty": self._git_dirty(),
                "avf_config_hash": avf_hash, "avf_risk_model_version": avf_version,
                "run_risk_model_version": getattr(self.cfg, "risk_model_version", None),
                "mem_mb": _mem_mb()}

    def _git_dirty(self) -> Optional[bool]:
        try:
            import subprocess
            out = subprocess.check_output(["git", "status", "--porcelain"],
                                          cwd=os.path.dirname(__file__),
                                          stderr=subprocess.DEVNULL).decode().strip()
            return bool(out)
        except Exception:  # noqa: BLE001
            return None

    def _git(self) -> Optional[str]:
        try:
            import subprocess
            return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__),
                                           stderr=subprocess.DEVNULL).decode().strip()
        except Exception:  # noqa: BLE001
            return None


def run_experiment(cfg: RunConfig, log_fn=None, cancel_fn=None) -> Dict[str, Any]:
    return ExperimentRunner(cfg, log_fn=log_fn, cancel_fn=cancel_fn).run()
