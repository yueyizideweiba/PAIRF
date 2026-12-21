# -*- coding: utf-8 -*-
"""预测输出契约 + 预测器封装（Stage 2）。

`PredictionBatch` 是下游（求解器/前端/KG）唯一消费的预测对象：
  * 每条模态是**可追溯的轨迹假设**（世界坐标、逐点、带不确定度），不是均值曲线；
  * `Σ p_k + p_u = 1` 恒成立；截断的低概率模态把质量并入 `p_u` 并记 `truncated_mass`；
  * 带 `model_type / checkpoint_id / calibration_id / horizon / dt / K / coordinate_transform`；
  * `joint=False` 表示这是**单参与者条件分布**（独立边际），并以 `joint_note` 说明近似。

`Predictor.predict()` 只接受 `OnlineContext`（无 `future_ground_truth`）；
`gnn_multimodal` 没有 checkpoint 时抛 `ModelUnavailable`，绝不静默降级成 CV。
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .graph_builder import GraphError, Normalizer, build_graph
from .model import MODEL_FORMAT, MODEL_TYPE, ModelSpec, build_model, model_signature

PREDICTION_SCHEMA = "trajectory-prediction/1.0.0"
TRUNCATION_POLICY = "dropped_prob_added_to_unknown"


class PredictionError(ValueError):
    pass


class ModelUnavailable(RuntimeError):
    def __init__(self, reason: str):
        self.reason = str(reason)
        super().__init__("[model_unavailable] %s" % reason)


MAX_PRED_SPEED_MPS = 45.0


def clamp_step_speed(xy, dt: float, max_speed_mps: float = MAX_PRED_SPEED_MPS,
                     current_speed_mps: float = None):
    """把预测轨迹的逐步位移钳到物理速度上限（方向不变）。

    模型残差乘上 `scale_m`（=1.2·v·horizon，高速时可达 120 m）后可能变成一步
    几十米的"瞬移"，进而被 sanity 判成 180 m/s 并让整条闭环失败。这里只钳位移、
    不改方向，并返回被钳的步数用于追溯。

    **上限必须跟着目标自身的速度走**：固定 45 m/s 的全局上限会把 highD 上真实
    以 57 m/s 行驶的车（autobahn 无限速路段）的匀速预测硬生生拉回来——实测 4 个
    这样的样本被钳了 14/15 步、轨迹偏差 34 m，把 highD 的 minADE 从 0.29 m 拉到
    1.19 m，看起来像"模型不如 CV"，其实是钳位器的锅。给了 `current_speed_mps`
    时上限取 `max(全局上限, 1.3×当前速度)`：车在 3 s 内加速超过 30% 是不现实的，
    但维持自己已有的速度完全正常。
    """
    if current_speed_mps is not None:
        max_speed_mps = max(float(max_speed_mps), 1.3 * float(current_speed_mps))
    import numpy as np
    p = np.asarray(xy, dtype=np.float64).copy()
    if p.ndim != 2 or p.shape[0] < 2:
        return p, 0
    lim = float(max_speed_mps) * float(dt)
    n = 0
    for i in range(1, p.shape[0]):
        d = p[i] - p[i - 1]
        norm = float(np.linalg.norm(d))
        if norm > lim > 0:
            p[i] = p[i - 1] + d * (lim / norm)
            n += 1
    return p, n


@dataclass
class TrajectoryMode:
    mode_id: int
    xy: List[List[float]]              # 世界 (x,z)，长度 Tf
    prob: float
    sigma_m: float                     # 到时刻 Tf 的位置不确定度（米，1σ）
    # 2×2 位置协方差（m²，行优先）。当前模型只有标量 σ，因此这里显式保存
    # 各向同性近似 [[σ²,0],[0,σ²]]；后续模型有协方差头时可直接替换。
    cov_xy: Optional[List[List[float]]] = None
    source: str = "model"              # model | cv_baseline | ca_baseline | ghost
    meta: Dict[str, Any] = field(default_factory=dict)

    def corridor95_m(self) -> float:
        """1.96σ 的 95% 置信半径（标量口径，用于前端圆环）。"""
        return float(1.96 * float(self.sigma_m))

    def cov_axes_95(self):
        """95% 椭圆的主/次半轴与朝向（世界 x-z，弧度）。无协方差时退化为圆。"""
        import math
        cov = self.cov_xy
        if cov is None:
            s = self.corridor95_m()
            return {"major_m": s, "minor_m": s, "angle_rad": 0.0,
                    "source": "isotropic_sigma"}
        a, b, d = float(cov[0][0]), float(cov[0][1]), float(cov[1][1])
        tr = a + d
        det = max(0.0, a * d - b * b)
        disc = max(0.0, tr * tr / 4.0 - det)
        l1 = tr / 2.0 + math.sqrt(disc)      # 主轴
        l2 = max(0.0, tr / 2.0 - math.sqrt(disc))
        ang = 0.5 * math.atan2(2.0 * b, a - d) if abs(b) > 1e-12 else (
            0.0 if a >= d else math.pi / 2.0)
        return {"major_m": 1.96 * math.sqrt(max(0.0, l1)),
                "minor_m": 1.96 * math.sqrt(max(0.0, l2)),
                "angle_rad": float(ang), "source": "cov_xy"}

    def to_dict(self) -> Dict[str, Any]:
        explicit = self.cov_xy is not None
        cov = self.cov_xy
        if cov is None:
            s2 = float(self.sigma_m) ** 2
            cov = [[s2, 0.0], [0.0, s2]]
        return {"mode_id": int(self.mode_id),
                "xy": [[round(float(x), 4), round(float(z), 4)] for x, z in self.xy],
                "prob": round(float(self.prob), 6),
                "sigma_m": round(float(self.sigma_m), 4),
                "cov_xy": [[round(float(cov[0][0]), 6), round(float(cov[0][1]), 6)],
                           [round(float(cov[1][0]), 6), round(float(cov[1][1]), 6)]],
                "corridor95_m": round(self.corridor95_m(), 4),
                "cov_axes_95": self.cov_axes_95(),
                "uncertainty_note": ("模型协方差（世界系，含时域剖面）" if explicit
                                     else "各向同性近似：cov=σ²I"),
                "source": self.source, "meta": self.meta}


@dataclass
class PredictionBatch:
    model_type: str
    checkpoint_id: Optional[str]
    calibration_id: Optional[str]
    dataset: str
    recording_id: int
    ego_id: int
    frame: int
    horizon_s: float
    dt: float
    k: int
    coordinate_transform: Dict[str, Any]
    modes: List[TrajectoryMode]
    p_unknown: float
    truncated_mass: float = 0.0
    truncated_policy: str = TRUNCATION_POLICY
    joint: bool = False
    joint_note: str = "单参与者条件分布；场景级联合假设未建模（独立边际近似）"
    ghosts: Optional[Dict[str, Any]] = None
    schema_version: str = PREDICTION_SCHEMA
    provenance: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    # ---- 质量守恒 ----
    def known_mass(self) -> float:
        return float(sum(m.prob for m in self.modes))

    def total_mass(self) -> float:
        return self.known_mass() + float(self.p_unknown)

    def check(self, atol: float = 1e-6) -> Dict[str, float]:
        if self.k != len(self.modes):
            raise PredictionError("K=%d 与 modes 数 %d 不一致" % (self.k, len(self.modes)))
        if not self.modes and abs(float(self.p_unknown) - 1.0) > 1e-6:
            raise PredictionError("没有任何模态时必须 p_unknown=1（拒绝/全未知路径）")
        for m in self.modes:
            if len(m.xy) != int(round(self.horizon_s / self.dt)):
                raise PredictionError("模态 %d 点数 %d 与 horizon/dt 不一致"
                                      % (m.mode_id, len(m.xy)))
            if not np.all(np.isfinite(np.asarray(m.xy, dtype=np.float64))):
                raise PredictionError("模态 %d 含 NaN/Inf" % m.mode_id)
            if not (0.0 <= m.prob <= 1.0):
                raise PredictionError("模态 %d 概率越界" % m.mode_id)
            if not math.isfinite(m.sigma_m) or m.sigma_m < 0:
                raise PredictionError("模态 %d 不确定度非法" % m.mode_id)
        if not (0.0 <= self.p_unknown <= 1.0):
            raise PredictionError("p_unknown 越界")
        tot = self.total_mass()
        if abs(tot - 1.0) > atol:
            raise PredictionError("概率质量不守恒：Σp_k+p_u=%.9f（应为 1）" % tot)
        if self.truncated_mass < 0 or self.truncated_mass > self.p_unknown + atol:
            raise PredictionError("truncated_mass 与 p_unknown 不一致")
        return {"known": self.known_mass(), "unknown": self.p_unknown, "total": tot,
                "truncated": self.truncated_mass}

    def top_modes(self, n: int = 3) -> List[TrajectoryMode]:
        return sorted(self.modes, key=lambda m: -m.prob)[:max(1, int(n))]

    def to_dict(self) -> Dict[str, Any]:
        self.check()
        return {"schema_version": self.schema_version, "model_type": self.model_type,
                "checkpoint_id": self.checkpoint_id,
                "calibration_id": self.calibration_id,
                "dataset": self.dataset, "recording_id": int(self.recording_id),
                "ego_id": int(self.ego_id), "frame": int(self.frame),
                "horizon_s": float(self.horizon_s), "dt": float(self.dt), "k": int(self.k),
                "coordinate_transform": self.coordinate_transform,
                "modes": [m.to_dict() for m in self.modes],
                "p_unknown": round(float(self.p_unknown), 6),
                "truncated_mass": round(float(self.truncated_mass), 6),
                "truncated_policy": self.truncated_policy,
                "joint": bool(self.joint), "joint_note": self.joint_note,
                "ghosts": self.ghosts, "provenance": self.provenance,
                "warnings": list(self.warnings)}


# --------------------------------------------------------------------------- checkpoint
def save_checkpoint(path: str, model, meta: Dict[str, Any]) -> str:
    import torch
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    payload = {"format": MODEL_FORMAT, "model_type": MODEL_TYPE,
               "signature": model_signature(model), "meta": dict(meta or {}),
               "state_dict": model.state_dict()}
    torch.save(payload, path)
    return path


def load_checkpoint(path: str, expected_format: str = MODEL_FORMAT):
    import torch
    if not path or not os.path.isfile(path):
        raise ModelUnavailable("checkpoint 不存在：%r" % (path,))
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001
        raise PredictionError("checkpoint 读取失败：%r" % (exc,))
    if not isinstance(payload, dict) or "format" not in payload:
        raise PredictionError("checkpoint 不是本框架格式")
    if payload["format"] != expected_format:
        raise PredictionError("checkpoint_version_mismatch：期望 %s，实际 %s"
                              % (expected_format, payload["format"]))
    sig = payload.get("signature") or {}
    if sig.get("type") != MODEL_TYPE:
        raise PredictionError("checkpoint 模型类型不匹配：%r" % (sig.get("type"),))
    _sd = payload.get("state_dict") or {}
    d_node = (int(_sd["node_in.0.weight"].shape[1])
              if "node_in.0.weight" in _sd else 14)
    spec = ModelSpec(d_node=d_node, d=int(sig.get("d", 64)), k_modes=int(sig.get("k_modes", 6)),
                     future_len=int(sig.get("future_len", 25)))
    model = build_model(spec)
    try:
        model.load_state_dict(payload["state_dict"])
    except Exception as exc:  # noqa: BLE001
        raise PredictionError("state_dict 与模型结构不匹配：%r" % (exc,))
    model.eval()
    return model, payload


def checkpoint_id(path: str) -> str:
    """短 id：文件名 + 大小 + 修改时间，避免同名覆盖后无法追溯。"""
    try:
        st = os.stat(path)
        h = 0
        for ch in os.path.basename(path):
            h = (h * 131 + ord(ch)) % (2 ** 31)
        return "%s-%08x-%d-%d" % (os.path.basename(path), h, int(st.st_size), int(st.st_mtime))
    except Exception:  # noqa: BLE001
        return os.path.basename(str(path))


# --------------------------------------------------------------------------- predictor
class Predictor:
    """gnn_multimodal 推理封装（无 checkpoint 直接拒绝）。"""

    def __init__(self, checkpoint_path: Optional[str] = None, calibration: Optional[Dict[str, Any]] = None,
                 horizon_s: float = 3.0, dt: float = 0.1, max_hist: int = 10,
                 # K=6 很小，默认不截断：高 p_u 时 0.02 的阈值会把唯一正确模态
                 # 丢掉（旧 test 因此从 5.1 m 被抬到 11.3 m）。显示截断只能显式开。
                 max_nodes: int = 16, min_mode_prob: float = 0.0):
        self.checkpoint_path = checkpoint_path
        self.calibration = calibration or {}
        self.horizon_s = float(horizon_s)
        self.dt = float(dt)
        self.max_hist = int(max_hist)
        self.max_nodes = int(max_nodes)
        self.min_mode_prob = float(min_mode_prob)
        if not checkpoint_path:
            raise ModelUnavailable("gnn_multimodal 需要 checkpoint；未提供，拒绝推理（可用 cv_baseline 调试管线）")
        self.model, payload = load_checkpoint(checkpoint_path)
        self.signature = payload.get("signature") or {}
        self.meta = payload.get("meta") or {}
        self.d_node = int(getattr(self.model.node_in[0], "in_features", 14))
        self.include_context = bool(self.d_node > 14)
        self.safety_cv = bool(self.meta.get("safety_cv"))
        # 旧 checkpoint 训练时固定 scale_m=10；新 checkpoint 记录 speed_horizon_v1。
        # 两者必须按各自训练时的规则推理，否则会引入新的训练/推理尺度不一致。
        pre = (self.meta.get("preprocess") or {})
        self.scale_policy = str(pre.get("scale_policy") or "fixed_10")
        self.cid = checkpoint_id(checkpoint_path)
        want_tf = int(round(self.horizon_s / self.dt))
        if int(self.signature.get("future_len", want_tf)) != want_tf:
            raise PredictionError("checkpoint 的未来长度 %r 与请求 horizon/dt=%d 不一致"
                                  % (self.signature.get("future_len"), want_tf))

    def predict(self, ctx, ghost_set: Optional[Any] = None) -> PredictionBatch:
        if hasattr(ctx, "future_ground_truth"):
            raise GraphError("predict 只接受 OnlineContext（禁止未来真值进入在线推理）")
        import torch
        from .graph_builder import recommended_scale
        scale_m = (recommended_scale(ctx, self.horizon_s)
                   if self.scale_policy.startswith("speed_horizon") else 10.0)
        sample = build_graph(ctx, max_nodes=self.max_nodes, max_hist=self.max_hist,
                             scale_m=scale_m, include_context=self.include_context)
        t0 = time.time()
        with torch.no_grad():
            out = self.model(
                torch.from_numpy(sample.node_feat).unsqueeze(0),
                torch.from_numpy(sample.node_mask).unsqueeze(0),
                torch.from_numpy(sample.edge_index).unsqueeze(0),
                torch.from_numpy(sample.edge_feat).unsqueeze(0),
                torch.from_numpy(sample.edge_mask).unsqueeze(0),
                torch.tensor([sample.ego_index]))
        traj = out["traj"][0].numpy()                       # [K,Tf,2] 局部
        logits = out["logits"][0].numpy()
        log_sigma = out["log_sigma"][0].numpy()
        ms = time.time() - t0
        batch = assemble_batch(ctx, sample.normalizer, traj, logits, log_sigma,
                               model_type=MODEL_TYPE, checkpoint_id=self.cid,
                               calibration=self.calibration, min_mode_prob=self.min_mode_prob,
                               horizon_s=self.horizon_s, dt=self.dt,
                               latency_ms=ms * 1e3, ghost_set=ghost_set,
                               provenance={"graph_version": sample.meta.get("graph_version"),
                                           "n_nodes": sample.meta.get("n_nodes"),
                                           "n_frames": sample.meta.get("n_frames"),
                                           "checkpoint_meta": self.meta})
        if self.safety_cv:
            ego = int(sample.ego_index)
            vw = np.asarray(sample.node_feat[-1, ego, 2:4], dtype=np.float64)
            c, s = math.cos(-float(sample.normalizer.yaw)), math.sin(-float(sample.normalizer.yaw))
            v = np.array([vw[0] * c - vw[1] * s, vw[0] * s + vw[1] * c])
            n = int(round(self.horizon_s / self.dt))
            ts = np.arange(1, n + 1, dtype=np.float64) * float(self.dt)
            world = sample.normalizer.from_local(v.reshape(1, 2) * ts.reshape(-1, 1))
            p = float(min(0.2, max(0.02, batch.p_unknown * 0.3)))
            batch.modes.append(TrajectoryMode(mode_id=len(batch.modes),
                                              xy=world.tolist(), prob=p,
                                              sigma_m=1.0, source="cv_baseline",
                                              meta={"note": "safety_cv：部署保底模态"}))
            batch.p_unknown = max(0.0, batch.p_unknown - p)
            batch.k = len(batch.modes)
            batch.warnings.append("safety_cv_mode：含 CV 保底模态，指标为 hybrid")
            batch.check()
        from .sanity import check_batch
        check_batch(batch, ctx, dt=self.dt)
        return batch


def _probabilities(logits: np.ndarray, calibration: Dict[str, Any]
                   ) -> np.ndarray:
    """K+1 路 softmax；校准只动未知项 logit（温度 + 偏移），不动已知模态的相对大小。"""
    lg = np.asarray(logits, dtype=np.float64).ravel()
    k = lg.size - 1
    temp = float(calibration.get("temperature", 1.0) or 1.0)
    offset = float(calibration.get("unknown_logit_offset", 0.0) or 0.0)
    lg = lg / max(1e-6, temp)
    lg[k] += offset
    lg = lg - lg.max()
    p = np.exp(lg)
    return p / p.sum()


def _anisotropic_cov(xy: Sequence[Sequence[float]], sigma_m: float,
                     lateral_ratio: float = 0.5) -> List[List[float]]:
    """从航向构造各向异性协方差：纵向 σ，横向 ratio·σ。

    这是对现有标量 σ 头的显式建模假设（不是学习出的协方差）；模型若有
    真正的协方差头，应直接替换该函数。
    """
    s = max(0.0, float(sigma_m))
    if s <= 0.0 or len(xy) < 2:
        return [[0.0, 0.0], [0.0, 0.0]]
    dx = float(xy[-1][0]) - float(xy[0][0])
    dz = float(xy[-1][1]) - float(xy[0][1])
    if abs(dx) + abs(dz) < 1e-9:
        dx, dz = 1.0, 0.0
    theta = math.atan2(dz, dx)
    c, sn = math.cos(theta), math.sin(theta)
    sl, st = s, s * float(lateral_ratio)
    # R diag(sl², st²) R^T
    a = c * c * sl * sl + sn * sn * st * st
    b = c * sn * (sl * sl - st * st)
    d = sn * sn * sl * sl + c * c * st * st
    return [[a, b], [b, d]]


def assemble_batch(ctx, normalizer: Normalizer, traj_local: np.ndarray, logits: np.ndarray,
                   log_sigma: np.ndarray, model_type: str, checkpoint_id: Optional[str],
                   calibration: Optional[Dict[str, Any]], min_mode_prob: float = 0.0,
                   horizon_s: float = 3.0, dt: float = 0.1, latency_ms: float = 0.0,
                   ghost_set: Optional[Any] = None,
                   provenance: Optional[Dict[str, Any]] = None) -> PredictionBatch:
    """把模型输出组装成 `PredictionBatch`（含截断与未知质量守恒）。"""
    p = _probabilities(logits, calibration or {})
    k = p.size - 1
    probs = p[:k].copy()
    p_u = float(p[k])
    tf = int(round(horizon_s / dt))
    # 截断低概率模态：质量并入未知，不允许消失
    keep = [i for i in range(k) if probs[i] >= float(min_mode_prob)]
    dropped = [i for i in range(k) if i not in keep]
    truncated = float(sum(probs[i] for i in dropped))
    if dropped:
        probs = np.array([probs[i] for i in keep]) if keep else np.zeros(0)
        p_u = p_u + truncated
    if probs.size == 0:
        # 全部被截断：不返回空预测，改成"全未知"；被移走的质量全部记入 truncated
        known_before = float(p[:k].sum())
        warnings = ["全部模态低于 min_mode_prob，返回全未知"]
        modes = []
        truncated = known_before
        p_u = 1.0
    else:
        probs = probs / max(1e-12, probs.sum()) * (1.0 - p_u)
        warnings = []
        modes = []
        for j, i in enumerate(keep):
            world = normalizer.from_local(traj_local[i])
            world, n_clamped = clamp_step_speed(world, dt)
            sigma = float(math.exp(float(np.clip(log_sigma[i], -6.0, 3.0)))) * normalizer.scale_m
            modes.append(TrajectoryMode(
                mode_id=int(i), xy=world.tolist(), prob=float(probs[j]), sigma_m=sigma,
                cov_xy=_anisotropic_cov(world, sigma),
                meta={"speed_clamped_steps": int(n_clamped)}))
    # 幽灵预算必须 ≤ p_u，且同一来源只计一次（见 ghosts.py）
    ghosts_payload = None
    if ghost_set is not None:
        ghosts_payload = ghost_set.to_dict()
        budget = float(ghosts_payload.get("total_mass", 0.0))
        if budget > p_u + 1e-9:
            ghosts_payload = ghost_set.scaled_to(p_u).to_dict()
            warnings.append("幽灵质量 %.4f 超过 p_u=%.4f，已按 p_u 缩放到同一预算"
                            % (budget, p_u))
    if truncated > 0:
        warnings.append("截断 %d 个低概率模态，质量 %.4f 并入 p_u" % (len(dropped), truncated))
    batch = PredictionBatch(
        model_type=model_type, checkpoint_id=checkpoint_id,
        calibration_id=(calibration or {}).get("calibration_id"),
        dataset=str(getattr(ctx, "dataset", "unknown")),
        recording_id=int(getattr(ctx, "recording_id", -1)),
        ego_id=int(ctx.ego_id), frame=int(ctx.frame), horizon_s=float(horizon_s),
        dt=float(dt), k=int(len(modes)), coordinate_transform=normalizer.to_dict(),
        modes=modes, p_unknown=float(p_u), truncated_mass=float(truncated),
        ghosts=ghosts_payload, warnings=warnings,
        provenance={"schema_version": PREDICTION_SCHEMA, "graph_version": "interaction-graph/1.0.0",
                    "latency_ms": round(float(latency_ms), 3),
                    "model_type": model_type, "checkpoint_id": checkpoint_id,
                    "n_candidate_modes": int(k), **(provenance or {})})
    batch.check()
    return batch
