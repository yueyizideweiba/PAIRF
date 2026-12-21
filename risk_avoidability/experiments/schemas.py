# -*- coding: utf-8 -*-
"""统一实验 schema（Stage 7）：配置、窗口、结果、manifest。

所有字段可 JSON 序列化；数值缺失统一用 `None + reason`，不写 0 冒充。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

SCHEMA_VERSION = "experiment-run/1.0.0"
CONFIG_SCHEMA = "experiment-config/1.1.0"
WINDOW_SCHEMA = "window-result/1.0.0"
METRICS_SCHEMA = "experiment-metrics/1.0.0"

BASELINES = ("cv", "ca", "legacy", "ttc", "thw", "gap")
MAIN_METHODS = ("gnn_multimodal", "v8_graph_gru")
ABLATIONS = ("top1", "no_ghosts", "no_kg", "open_loop", "no_asm", "no_unknown")


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()[:16]


@dataclass
class DatasetSpec:
    name: str
    data_dir: Optional[str] = None
    recordings: Optional[List[int]] = None
    max_recordings: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "data_dir": self.data_dir,
                "recordings": self.recordings, "max_recordings": self.max_recordings}


@dataclass
class MethodSpec:
    name: str
    kind: str = "baseline"          # baseline | main | ablation
    predictor: str = "cv"           # cv|ca|legacy|ttc|thw|gap|gnn_multimodal|v8_graph_gru|qtp
    checkpoint: Optional[str] = None
    calibration: Optional[str] = None
    ablation: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "predictor": self.predictor,
                "checkpoint": self.checkpoint, "calibration": self.calibration,
                "ablation": self.ablation, "params": self.params}


@dataclass
class RunConfig:
    datasets: List[DatasetSpec]
    methods: List[MethodSpec]
    out_dir: str
    # 统一 runner 的判据版本：默认走新动作条件语义；legacy 必须显式拒绝，
    # 不能在“配置写 legacy”的情况下静默跑新求解器。
    risk_model_version: str = "action_conditioned_v2"
    start_frame: int = 40
    frame_stride: int = 60
    max_windows_per_recording: int = 1
    history_frames: int = 20
    horizon_s: float = 3.0
    dt_pred: float = 0.2
    epsilon: float = 0.05
    # h_k 必须是“模态内碰撞比例”；默认至少 8 个分布内样本，禁止用单点 0/1
    # 冒充分布。旧兼容/夹具可显式传 1，但结果会带 single_sample_per_mode 标记。
    samples_per_mode: int = 8
    ego: str = "auto"                # auto | <track id>
    dynamics: Dict[str, Any] = field(default_factory=lambda: {
        "mu": 0.8, "t_react": 0.7, "jerk_mps3": 20.0,
        "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75})
    occlusion: str = "none"          # none | explicit
    use_kg: bool = False
    # LRP 边界门控（知识图谱第二通道）：图上 ego–参与者 的物理制动边界若在近
    # lrp_gate_window 帧中有 ≥lrp_gate_k 帧"越界概率"大于 lrp_gate_tau，则
    # p_hit0≤ε 也不得判 safe。默认阈值取与机会约束同级的 ε：只有当事后踩刹车
    # 已经来不及的概率超过同一个置信水平时，才否决安全。
    use_lrp_gate: bool = False
    lrp_gate_tau: float = 0.05
    lrp_gate_k: int = 2
    lrp_gate_window: int = 3
    # 边界本身的口径：True 时面间距只在横向包围盒重叠时才有定义（邻道并排不触发）。
    lrp_gate_lane_aware: bool = True
    use_spatial: bool = False       # 生成当前窗口的概率风险场/危险包络（成本较高）
    spatial_half_m: float = 9.0
    spatial_res_m: float = 3.0
    spatial_max_cells: int = 25
    use_mpc: bool = False
    use_asm: bool = False
    # 05 闭环：前瞻帧数（当前帧之后的上下文数）与执行延迟（叠加到动作反应时间）
    control_lookahead: int = 2
    control_delay_s: float = 0.1
    # KG corrector 的证据门槛（默认 20；短序列可下调，但会降低统计可信度）
    kg_min_evidence: int = 20
    kg_min_per_mode: int = 5
    # 未知质量 r_u 的口径：upper_bound（默认，r_u=p_u）或 calibrated（离线负样本证据）
    # reachability：r_u = p_u·P(contact|miss)，未知质量按"仍会接触"的条件概率计入；
    # upper_bound：r_u = p_u（把未命中全算作碰撞，仅作消融对照）
    unknown_policy: str = "reachability"
    unknown_evidence: Optional[str] = None   # calibrated 证据 JSON 路径
    # 场景级未知质量聚合：max（最坏单参与者，默认）| independent（1-Π 连乘，保守上界）
    unknown_aggregation: str = "max"
    # 碰撞概率估计量：analytic（解析高斯积分，默认）| mc（蒙特卡洛计数，消融用）
    estimator: str = "analytic"
    # 共形预测区域校准文件（conformal.save 的产物）；None → 不缩放 σ 并在产物里标明
    conformal: Optional[str] = None
    seed: int = 0
    resume: bool = True
    max_workers: int = 1
    max_mem_mb: Optional[int] = None
    artifacts: str = "summary"       # summary | full
    schema_version: str = CONFIG_SCHEMA

    def to_dict(self) -> Dict[str, Any]:
        return {"schema_version": self.schema_version,
                "datasets": [d.to_dict() for d in self.datasets],
                "methods": [m.to_dict() for m in self.methods],
                "out_dir": self.out_dir,
                "risk_model_version": self.risk_model_version,
                "start_frame": self.start_frame,
                "frame_stride": self.frame_stride,
                "max_windows_per_recording": self.max_windows_per_recording,
                "history_frames": self.history_frames, "horizon_s": self.horizon_s,
                "dt_pred": self.dt_pred, "epsilon": self.epsilon,
                "samples_per_mode": self.samples_per_mode, "ego": self.ego,
                "dynamics": self.dynamics, "occlusion": self.occlusion,
                "use_kg": self.use_kg, "use_spatial": self.use_spatial,
                "use_lrp_gate": self.use_lrp_gate,
                "lrp_gate_tau": self.lrp_gate_tau,
                "lrp_gate_k": self.lrp_gate_k,
                "lrp_gate_window": self.lrp_gate_window,
                "lrp_gate_lane_aware": self.lrp_gate_lane_aware,
                "spatial_half_m": self.spatial_half_m,
                "spatial_res_m": self.spatial_res_m,
                "spatial_max_cells": self.spatial_max_cells,
                "use_mpc": self.use_mpc, "use_asm": self.use_asm,
                "control_lookahead": self.control_lookahead,
                "control_delay_s": self.control_delay_s,
                "kg_min_evidence": self.kg_min_evidence,
                "kg_min_per_mode": self.kg_min_per_mode,
                "unknown_policy": self.unknown_policy,
                "unknown_evidence": self.unknown_evidence,
                "unknown_aggregation": self.unknown_aggregation,
                "estimator": self.estimator,
                "conformal": self.conformal,
                "seed": self.seed, "resume": self.resume, "max_workers": self.max_workers,
                "max_mem_mb": self.max_mem_mb, "artifacts": self.artifacts}

    def fingerprint(self) -> str:
        d = self.to_dict()
        d.pop("resume", None)
        d.pop("out_dir", None)
        return _sha(d)

    def validate(self) -> List[str]:
        errs = []
        if not self.datasets:
            errs.append("datasets 不能为空")
        if not self.methods:
            errs.append("methods 不能为空")
        for m in self.methods:
            if m.kind not in ("baseline", "main", "ablation"):
                errs.append("method %s 的 kind 非法" % m.name)
            if m.kind == "main" and m.predictor not in ("gnn_multimodal", "v8_graph_gru", "qtp"):
                errs.append("main 方法必须用 gnn_multimodal、v8_graph_gru 或 qtp")
            if m.kind == "ablation" and m.ablation not in ABLATIONS:
                errs.append("ablation %r 不在 %s" % (m.ablation, ABLATIONS))
            if m.ablation == "no_unknown" and m.kind != "ablation":
                errs.append("no_unknown 只能作为消融，不能是生产默认")
        if self.risk_model_version not in ("legacy_pairwise_v1",
                                           "action_conditioned_v2"):
            errs.append("risk_model_version 必须是 legacy_pairwise_v1 或 "
                        "action_conditioned_v2（实际 %r）" % self.risk_model_version)
        if self.horizon_s <= 0:
            errs.append("horizon_s 必须 > 0")
        if not (0.0 < self.epsilon < 1.0):
            errs.append("epsilon 必须在 (0,1)")
        if self.spatial_half_m <= 0 or self.spatial_res_m <= 0:
            errs.append("spatial_half_m/spatial_res_m 必须 > 0")
        if int(self.spatial_max_cells) < 4:
            errs.append("spatial_max_cells 至少 4")
        if int(self.kg_min_evidence) < 1 or int(self.kg_min_per_mode) < 1:
            errs.append("kg_min_evidence / kg_min_per_mode 必须 ≥ 1")
        if int(self.control_lookahead) < 1:
            errs.append("control_lookahead 至少 1")
        if float(self.control_delay_s) < 0:
            errs.append("control_delay_s 不能为负")
        if self.estimator not in ("analytic", "mc"):
            errs.append("estimator 必须是 analytic 或 mc（实际 %r）" % self.estimator)
        if self.conformal is not None and not str(self.conformal).strip():
            errs.append("conformal 给了空字符串；不用就设 None")
        if self.unknown_aggregation not in ("max", "independent"):
            errs.append("unknown_aggregation 必须是 max 或 independent（实际 %r）"
                        % self.unknown_aggregation)
        if self.unknown_policy not in ("reachability", "upper_bound", "calibrated"):
            errs.append("unknown_policy 必须是 reachability/upper_bound/calibrated"
                        "（实际 %r）" % self.unknown_policy)
        if self.unknown_policy == "calibrated" and not self.unknown_evidence:
            errs.append("unknown_policy=calibrated 必须给 unknown_evidence 路径")
        return errs

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RunConfig":
        ds = [DatasetSpec(**x) for x in d.get("datasets", [])]
        ms = [MethodSpec(**x) for x in d.get("methods", [])]
        known = {k: v for k, v in d.items() if k not in ("datasets", "methods")}
        known.pop("schema_version", None)
        return cls(datasets=ds, methods=ms, **known)


@dataclass
class WindowSpec:
    window_id: str
    dataset: str
    recording_id: int
    frame: int
    ego_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"window_id": self.window_id, "dataset": self.dataset,
                "recording_id": self.recording_id, "frame": self.frame,
                "ego_id": self.ego_id}


@dataclass
class WindowResult:
    window_id: str
    dataset: str
    recording_id: int
    frame: int
    method: str
    status: str = "ok"              # ok | unavailable | error | skipped
    reason: Optional[str] = None
    risk_label: Optional[str] = None      # risk | no_risk | censored | unknown
    collision: Optional[bool] = None
    phase: Optional[str] = None
    prediction: Dict[str, Any] = field(default_factory=dict)
    risk: Dict[str, Any] = field(default_factory=dict)
    lrp: Dict[str, Any] = field(default_factory=dict)
    control: Dict[str, Any] = field(default_factory=dict)
    timing_ms: Dict[str, Any] = field(default_factory=dict)
    series: List[Dict[str, Any]] = field(default_factory=list)
    bev: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = WINDOW_SCHEMA

    def to_dict(self) -> Dict[str, Any]:
        return {"schema_version": self.schema_version, "window_id": self.window_id,
                "dataset": self.dataset, "recording_id": self.recording_id,
                "frame": self.frame, "method": self.method, "status": self.status,
                "reason": self.reason, "risk_label": self.risk_label,
                "collision": self.collision, "phase": self.phase,
                "prediction": self.prediction, "risk": self.risk, "lrp": self.lrp,
                "control": self.control, "timing_ms": self.timing_ms,
                "series": self.series, "bev": self.bev}


def window_id(dataset: str, recording_id: int, frame: int, ego_id: Optional[int]) -> str:
    return "%s-r%s-f%s-e%s" % (dataset, int(recording_id), int(frame),
                               "auto" if ego_id is None else int(ego_id))
