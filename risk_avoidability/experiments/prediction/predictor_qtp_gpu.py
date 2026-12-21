# -*- coding: utf-8 -*-
"""QTP 推理包装：分位数输出 → PredictionBatch（与 v8/CV 同契约）。

分位数怎么变成下游要的 σ
------------------------
下游 `solver/analytic_contact` 做的是高斯积分，需要一个 σ；而 QTP 给的是
分位数区间 `[q_lo, q_hi]`。把区间折算成等效 σ：对正态分布，
`q_{1-α/2} − q_{α/2} = 2 z_{1-α/2} σ`，故

    σ_eff = (q_hi − q_lo) / (2 z_{1-α/2})

α=0.1（默认分位数 0.05/0.95）时 z=1.6449。注意这只是把**区间宽度**翻译成
密度尺度。共形位置区域在分数可交换的条件下有边缘覆盖保证，接触分值需单独验证。

逐步 σ 写进 `meta["cov_profile"]`，这样时域结构（近端窄、远端宽）能一路传到
风险场，不会像早期实现那样被折成一个标量。
"""
from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, Optional

import numpy as np

from .graph_builder import build_graph, recommended_scale
from .model_cqr import (DEFAULT_QUANTILES, MODEL_FORMAT_QTP, MODEL_TYPE_QTP,
                        QuantileTrajectoryPredictor)
from .predictor import (PREDICTION_SCHEMA, PredictionBatch, PredictionError,
                        TrajectoryMode, checkpoint_id, clamp_step_speed)

DOMAINS = {"inD": 0, "rounD": 1, "highD": 2, "exiD": 3}


def _z(alpha: float) -> float:
    """标准正态 1−α/2 分位数（无 scipy 时用有理逼近，精度足够）。"""
    p = 1.0 - float(alpha) / 2.0
    # Acklam 逼近
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > 1 - pl:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


class PredictorQTP:
    def __init__(self, checkpoint_path: str, horizon_s: float = 3.0, dt: float = 0.2,
                 max_hist: int = 12, max_nodes: int = 16, calibration=None, device: str = "cpu"):
        import torch
        self.device = torch.device(device)
        if not os.path.isfile(checkpoint_path):
            raise PredictionError("QTP checkpoint 不存在：%r" % (checkpoint_path,))
        self.ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if self.ckpt.get("format") != MODEL_FORMAT_QTP:
            raise PredictionError("不是 QTP checkpoint：%r" % (self.ckpt.get("format"),))
        sig = self.ckpt.get("signature") or {}
        self.velocity_decoder = sig.get("decoder") == "velocity_v1"
        if self.velocity_decoder and (abs(horizon_s-3.)>1e-6 or abs(dt-.2)>1e-6):
            raise PredictionError("Velocity QTP requires horizon_s=3, dt=0.2")
        self.quantiles = tuple(sig.get("quantiles", DEFAULT_QUANTILES))
        self.model = QuantileTrajectoryPredictor.from_signature(sig)
        self.model.load_state_dict(self.ckpt["state_dict"])
        self.model.eval()
        self.model.to(self.device)
        self.horizon_s, self.dt = float(horizon_s), float(dt)
        # 历史长度由检查点自带（训练时的 history_frames）。旧检查点没有这个键，
        # 就沿用调用方给的值，行为不变；新检查点则强制对齐，避免训练/推理历史
        # 长度不一致这种静默的性能损失。
        self.max_hist = int(sig.get("history", max_hist))
        self.max_nodes = int(max_nodes)
        self.cid = checkpoint_id(checkpoint_path)
        self.calibration = dict(calibration or {})
        # 区间 → σ 的换算常数：外侧两个分位数之间是 2z σ
        alpha = 2.0 * float(min(self.quantiles))
        self.z = _z(alpha)
        self.alpha = alpha

    def predict(self, ctx):
        import torch
        if hasattr(ctx, "future_ground_truth"):
            raise PredictionError("QTP Predictor 只接受 OnlineContext")
        if self.velocity_decoder and abs(ctx.fps-25.)>1e-6:
            raise PredictionError("Velocity QTP requires 25 Hz history")
        if self.velocity_decoder:
            if getattr(ctx, "dataset", None) not in DOMAINS:
                raise PredictionError("Velocity QTP requires a known LevelX domain")
            frames = sorted(f for f in ctx.history_frames if f <= ctx.frame)[-20:]
            if not frames or frames != list(range(ctx.frame-len(frames)+1, ctx.frame+1)):
                raise PredictionError("Expected consecutive 25 Hz frame indices")
        scale = recommended_scale(ctx, self.horizon_s)
        g = build_graph(ctx, max_nodes=self.max_nodes, max_hist=self.max_hist,
                        scale_m=scale,
                        include_context=int(self.ckpt["signature"].get("node_dim", 14)) > 14)
        vw = np.asarray(g.node_feat[-1, g.ego_index, 2:4], dtype=np.float64)
        c, s = math.cos(-float(g.normalizer.yaw)), math.sin(-float(g.normalizer.yaw))
        vl = torch.tensor([[vw[0] * c - vw[1] * s, vw[0] * s + vw[1] * c]],
                          dtype=torch.float32, device=self.device)
        dom = torch.tensor([DOMAINS.get(str(getattr(ctx, "dataset", "")), 0)],
                           device=self.device)
        t0 = time.time()
        with torch.no_grad():
            out = self.model(torch.from_numpy(g.node_feat).unsqueeze(0).to(self.device),
                             torch.from_numpy(g.node_mask).unsqueeze(0).to(self.device),
                             torch.from_numpy(g.edge_index).unsqueeze(0).to(self.device),
                             torch.from_numpy(g.edge_feat).unsqueeze(0).to(self.device),
                             torch.from_numpy(g.edge_mask).unsqueeze(0).to(self.device),
                             torch.tensor([g.ego_index], device=self.device), ego_vel_local=vl,
                             domain_id=dom,
                             scale_m=torch.tensor([float(g.normalizer.scale_m)], device=self.device))
        qt = out["quantiles"][0].detach().cpu().numpy()            # [K,T,2,Q]
        logits = out["logits"][0].detach().cpu().numpy()
        n_steps = int(max(1, round(self.horizon_s / max(1e-6, self.dt))))
        if qt.shape[1] > n_steps:
            qt = qt[:, :n_steps]
        pi = np.exp(logits - logits.max()); pi = pi / pi.sum()
        Q = qt.shape[-1]
        med = qt[..., Q // 2]                        # [K,T,2]
        lo, hi = qt[..., 0], qt[..., -1]
        # 区间宽度 → 等效 σ（局部系），再按 scale 还原到米
        sig_local = np.maximum(hi - lo, 1e-6) / (2.0 * self.z)   # [K,T,2]
        sig_m = sig_local * float(g.normalizer.scale_m)
        _v0_mps = float(np.hypot(vw[0], vw[1])) * float(g.normalizer.scale_m)
        modes = []
        cy, sy = math.cos(float(g.normalizer.yaw)), math.sin(float(g.normalizer.yaw))
        for k in range(med.shape[0]):
            world = g.normalizer.from_local(med[k])
            world, n_cl = clamp_step_speed(world, self.dt,
                                            current_speed_mps=_v0_mps)
            cov = []
            for t in range(sig_m.shape[1]):
                d0, d1 = float(sig_m[k, t, 0]) ** 2, float(sig_m[k, t, 1]) ** 2
                cov.append([round(cy * cy * d0 + sy * sy * d1, 6),
                            round(cy * sy * (d0 - d1), 6),
                            round(sy * sy * d0 + cy * cy * d1, 6)])
            last = cov[-1]
            modes.append(TrajectoryMode(
                mode_id=k, xy=world.tolist(), prob=float(pi[k]),
                sigma_m=float(np.sqrt(max(1e-8, (last[0] + last[2]) / 2.0))),
                cov_xy=[[last[0], last[1]], [last[1], last[2]]], source="model",
                meta={"qtp": True,
                      "cov_profile": {"dt": float(self.dt), "cov": cov,
                                      "convention": "world_xz (xx, xz, zz)",
                                      "source": "quantile_interval"},
                      "quantiles": list(self.quantiles),
                      "speed_clamped_steps": int(n_cl)}))
        batch = PredictionBatch(
            model_type=MODEL_TYPE_QTP, checkpoint_id=self.cid, calibration_id=None,
            dataset=str(getattr(ctx, "dataset", "unknown")),
            recording_id=int(getattr(ctx, "recording_id", -1)),
            ego_id=int(ctx.ego_id), frame=int(ctx.frame),
            horizon_s=self.horizon_s, dt=self.dt, k=len(modes),
            coordinate_transform={"origin": list(g.normalizer.origin),
                                  "yaw": float(g.normalizer.yaw),
                                  "scale_m": float(g.normalizer.scale_m),
                                  "frame": "world_xz"},
            modes=modes, p_unknown=float(pi[-1]),
            provenance={"schema_version": PREDICTION_SCHEMA,
                        "graph_version": g.meta.get("graph_version"),
                        "latency_ms": round((time.time() - t0) * 1e3, 3),
                        "sigma_from": "quantile_interval/(2z)", "z": round(self.z, 4)},
            warnings=["QTP：分位数回归；σ 由区间宽度折算，覆盖保证由共形层提供"])
        if self.velocity_decoder:
            batch.provenance.update(decoder="velocity_v1", score_calibration=self.model.cal.detach().cpu().tolist())
            batch.warnings = ["逐时位置区域与接触风险分值需分开验证"]
        if "motion_logits" in out:
            motion_prob = out["motion_logits"][0].detach().cpu().softmax(-1).tolist()
            batch.provenance["motion_proxy_probabilities"] = dict(zip(
                ("steady", "positive_longitudinal", "negative_longitudinal",
                 "positive_lateral", "negative_lateral"), motion_prob))
        batch.check()
        from .sanity import check_batch
        check_batch(batch, ctx, dt=self.dt)
        return batch
