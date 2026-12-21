# -*- coding: utf-8 -*-
"""Predictor for the v8 Graph-GRU + CV-residual model."""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, Optional

import numpy as np

from .graph_builder import build_graph, recommended_scale
from .model_v8 import GraphGRUCTRV, MODEL_FORMAT_V8, MODEL_TYPE_V8
from .predictor import (PREDICTION_SCHEMA, PredictionBatch, PredictionError,
                        TrajectoryMode, checkpoint_id, clamp_step_speed)


class PredictorV8:
    def __init__(self, checkpoint_path: str, horizon_s: float = 5.0,
                 dt: float = 0.2, max_hist: int = 12, max_nodes: int = 16,
                 calibration=None):
        import torch
        if not os.path.isfile(checkpoint_path):
            raise PredictionError("v8 checkpoint 不存在：%r" % (checkpoint_path,))
        self.ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if self.ckpt.get("format") != MODEL_FORMAT_V8:
            raise PredictionError("不是 v8 checkpoint：%r" % (self.ckpt.get("format"),))
        sig = self.ckpt.get("signature") or {}
        self.model = GraphGRUCTRV(d_node=int(sig.get("node_dim", 14)),
                                  d=int(sig.get("d", 64)),
                                  k_modes=int(sig.get("k_modes", 6)),
                                  future_len=int(sig.get("future_len", 25)),
                                  dt=float(sig.get("dt", dt)),
                                  use_cov=bool(sig.get("cov", False)),
                                  n_domains=int(sig.get("domains", 0)))
        self.model.load_state_dict(self.ckpt["state_dict"])
        self.model.eval()
        self.base = str(sig.get("base", "cv"))
        self.domains = int(sig.get("domains", 0))
        self.include_context = bool(sig.get("context", False)) or int(
            sig.get("node_dim", 14)) > 14
        self.sigma_scale = 1.0
        _cc = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)),
                           "cov_calibration.json")
        if os.path.isfile(_cc):
            try:
                self.sigma_scale = float(json.load(open(_cc, encoding="utf-8"))
                                         .get("sigma_scale", 1.0))
            except Exception:
                self.sigma_scale = 1.0
        self.calibration = dict(calibration or {})
        self.p_u_star = float(self.calibration.get("p_u_star", 1.0))
        self.horizon_s = float(horizon_s)
        self.dt = float(dt)
        self.max_hist = int(max_hist)
        self.max_nodes = int(max_nodes)
        self.cid = checkpoint_id(checkpoint_path)

    def predict(self, ctx):
        import torch
        if hasattr(ctx, "future_ground_truth"):
            raise PredictionError("v8 Predictor 只接受 OnlineContext")
        scale = recommended_scale(ctx, self.horizon_s)
        g = build_graph(ctx, max_nodes=self.max_nodes, max_hist=self.max_hist,
                        scale_m=scale, include_context=self.include_context)
        vw = np.asarray(g.node_feat[-1, g.ego_index, 2:4], dtype=np.float64)
        c, s = math.cos(-float(g.normalizer.yaw)), math.sin(-float(g.normalizer.yaw))
        vl = torch.tensor([vw[0] * c - vw[1] * s, vw[0] * s + vw[1] * c],
                          dtype=torch.float32).reshape(1, 2)
        aw = np.clip((vw - np.asarray(g.node_feat[-2, g.ego_index, 2:4],
                                      dtype=np.float64)) *
                     float(getattr(ctx, "fps", 10.0)), -1.5, 1.5)
        al = torch.tensor([aw[0] * c - aw[1] * s, aw[0] * s + aw[1] * c],
                          dtype=torch.float32).reshape(1, 2)
        t0 = time.time()
        with torch.no_grad():
            out = self.model(torch.from_numpy(g.node_feat).unsqueeze(0),
                             torch.from_numpy(g.node_mask).unsqueeze(0),
                             torch.from_numpy(g.edge_index).unsqueeze(0),
                             torch.from_numpy(g.edge_feat).unsqueeze(0),
                             torch.from_numpy(g.edge_mask).unsqueeze(0),
                             torch.tensor([g.ego_index]), ego_vel_local=vl,
                             ego_acc_local=(al if self.base == "ca" else None),
                             domain_id=torch.tensor([{"inD":0,"rounD":1,"highD":2,"exiD":3}.get(str(getattr(ctx,"dataset","")),0)]))
        traj = out["traj"][0].numpy()
        logits = out["logits"][0].numpy()
        sigma = np.exp(out["log_sigma"][0].numpy())
        cov_steps = out.get("log_sigma_steps")
        # checkpoint 的 future_len（如 5 s × 0.2 = 25 步）可能长于本次请求的 horizon
        # （框架默认 3 s → 15 步）。按请求 horizon 截断，否则 batch.check 会以
        # "点数与 horizon/dt 不一致"拒绝整条预测。
        n_steps = int(max(1, round(float(self.horizon_s) / max(1e-6, float(self.dt)))))
        if traj.shape[1] > n_steps:
            traj = traj[:, :n_steps, :]
        if cov_steps is not None and cov_steps.shape[2] > n_steps:
            cov_steps = cov_steps[:, :, :n_steps, :]
        if self.calibration.get("status") == "ok":
            logits = logits / max(1e-6, float(self.calibration.get("temperature", 1.0)))
            logits[-1] += float(self.calibration.get("unknown_logit_offset", 0.0))
        pi = np.exp(logits - logits.max())
        pi = pi / pi.sum()
        _v0_mps = float(np.hypot(vw[0], vw[1])) * float(g.normalizer.scale_m)
        modes = []
        cy = math.cos(float(g.normalizer.yaw))
        sy = math.sin(float(g.normalizer.yaw))

        def _rot_diag(d0: float, d1: float):
            """局部系对角方差 diag(d0,d1) → 世界系 2×2（x,z 顺序）。"""
            return [[cy * cy * d0 + sy * sy * d1, cy * sy * (d0 - d1)],
                    [cy * sy * (d0 - d1), sy * sy * d0 + cy * cy * d1]]

        for k in range(traj.shape[0]):
            world = g.normalizer.from_local(traj[k])
            world, n_clamped = clamp_step_speed(world, self.dt,
                                            current_speed_mps=_v0_mps)
            profile = None
            if cov_steps is not None:
                # 逐步对角方差（模型 cov 头）→ 世界系协方差，保留整条时域
                ls = cov_steps[0, k].numpy().astype(float)          # [T,2]
                d = (np.exp(ls) * float(g.normalizer.scale_m) * self.sigma_scale) ** 2
                cov_list = []
                for t in range(d.shape[0]):
                    c = _rot_diag(float(d[t, 0]), float(d[t, 1]))
                    cov_list.append([round(c[0][0], 6), round(c[0][1], 6),
                                     round(c[1][1], 6)])
                cov = [[cov_list[-1][0], cov_list[-1][1]],
                       [cov_list[-1][1], cov_list[-1][2]]]
                sig_m = float(np.sqrt(max(1e-8, (cov[0][0] + cov[1][1]) / 2.0)))
                profile = {"dt": float(self.dt), "cov": cov_list,
                           "convention": "world_xz (xx, xz, zz)"}
            else:
                # 无协方差头：各向同性，但同样显式给 2×2（世界系无旋转问题）
                cov = None
                sig_m = float(sigma[k]) * float(g.normalizer.scale_m) * self.sigma_scale
            modes.append(TrajectoryMode(mode_id=k, xy=world.tolist(),
                                        prob=float(pi[k]), sigma_m=sig_m,
                                        cov_xy=cov, source="model",
                                        meta={"v8": True,
                                              "cov_profile": profile,
                                              "speed_clamped_steps": int(n_clamped)}))
        batch = PredictionBatch(
            model_type=MODEL_TYPE_V8, checkpoint_id=self.cid, calibration_id=None,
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
                        "latency_ms": round((time.time() - t0) * 1e3, 3)},
            warnings=["v8：Graph-GRU + CTRV/CV-residual；输出仍为单参与者条件分布"])
        batch.check()
        from .sanity import check_batch
        check_batch(batch, ctx, dt=self.dt)
        return batch
