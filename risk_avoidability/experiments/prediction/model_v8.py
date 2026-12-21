# -*- coding: utf-8 -*-
"""v8: Graph-GRU encoder + CTRV decoder + CV residual + mixture NLL.

This is deliberately different from v6/v7's "absolute trajectory + fixed anchor":
* Graph-GRU: per-frame gated message passing over the interaction graph, then a
  GRU over history (RiskNet/MTP-GO style eq. 14-19).
* History attention over the ego representation (eq. 20-21).
* Decoder predicts normalized (acceleration, yaw-rate) controls and integrates
  a CTRV model; zero control == constant velocity, so CV is the initialization
  and the residual is learned.
* Mixture NLL over K modes (eq. 25), not best-mode L2 + CE.

The model works in the same normalized local frame as v6/v7, so it can reuse
`training_data.batch_tensors` and the SceneWindow/normalizer contracts.
"""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_FORMAT_V8 = "avf-graph-gru-ctrv/1.0.0"
MODEL_TYPE_V8 = "graph_gru_ctrv"


class GraphGRUCTRV(nn.Module):
    def __init__(self, d_node: int = 14, d_edge: int = 8, d: int = 64,
                 k_modes: int = 6, future_len: int = 25, dt: float = 0.2,
                 dropout: float = 0.1, use_cov: bool = False, n_domains: int = 0):
        super().__init__()
        self.d = int(d)
        self.k = int(k_modes)
        self.future_len = int(future_len)
        self.dt = float(dt)
        self.node_in = nn.Sequential(nn.Linear(d_node, d), nn.ReLU(),
                                     nn.Dropout(dropout))
        self.msg = nn.Sequential(nn.Linear(d + d_edge, d), nn.ReLU(),
                                 nn.Linear(d, d))
        self.gate_r = nn.Linear(2 * d, d)
        self.gate_z = nn.Linear(2 * d, d)
        self.cand = nn.Linear(2 * d, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.hist_score = nn.Linear(d, 1)
        self.mode_emb = nn.Parameter(torch.randn(self.k, d) * 0.1)
        self.mode_gate = nn.Linear(2 * d, d)
        self.ctrl = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(),
                                  nn.Linear(2 * d, self.future_len * 2))
        self.logits = nn.Sequential(nn.Linear(d, d), nn.ReLU(),
                                    nn.Linear(d, self.k + 1))
        self.log_sigma = nn.Linear(d, self.k)
        self.use_cov = bool(use_cov)
        self.n_domains = int(n_domains)
        self.domain_emb = (nn.Embedding(self.n_domains, d)
                           if self.n_domains > 0 else None)
        if self.domain_emb is not None:
            nn.init.zeros_(self.domain_emb.weight)
        # per-step diagonal covariance in the local frame (long/lat);
        # learned, not a fixed EKF process-noise copy.
        self.cov_head = (nn.Linear(d, self.k * self.future_len * 2)
                         if self.use_cov else None)
        if self.cov_head is not None:
            nn.init.zeros_(self.cov_head.weight)
            nn.init.constant_(self.cov_head.bias, math.log(0.12))
        # zero last layer -> zero residual -> exact CV at init
        nn.init.zeros_(self.ctrl[-1].weight)
        nn.init.zeros_(self.ctrl[-1].bias)
        self.res_scale = 0.5

    def _graph_message(self, h, edge_index, edge_feat, edge_mask):
        """h:[B,N,D] -> h':[B,N,D] with gated neighbor aggregation."""
        B, N, D = h.shape
        E = edge_index.size(-1)
        src = edge_index[:, 0]
        dst = edge_index[:, 1]
        hi = h.gather(1, src.reshape(B, E, 1).expand(B, E, D))
        hj = h.gather(1, dst.reshape(B, E, 1).expand(B, E, D))
        m = self.msg(torch.cat([hi, edge_feat], dim=-1)) * edge_mask.unsqueeze(-1).float()
        agg = torch.zeros_like(h)
        denom = torch.zeros((B, N, 1), dtype=h.dtype, device=h.device)
        agg.scatter_add_(1, dst.reshape(B, E, 1).expand(B, E, D), m)
        denom.scatter_add_(1, dst.reshape(B, E, 1),
                           edge_mask.float().reshape(B, E, 1))
        agg = agg / denom.clamp_min(1.0)
        cat = torch.cat([h, agg], dim=-1)
        r = torch.sigmoid(self.gate_r(cat))
        z = torch.sigmoid(self.gate_z(cat))
        cand = torch.tanh(self.cand(torch.cat([h, r * agg], dim=-1)))
        return (1.0 - z) * h + z * cand

    def forward(self, node_feat, node_mask, edge_index, edge_feat, edge_mask,
                ego_index: torch.Tensor, ego_vel_local=None,
                ego_acc_local=None, domain_id=None) -> Dict[str, torch.Tensor]:
        B, T, N, _ = node_feat.shape
        h = self.node_in(node_feat)                         # [B,T,N,D]
        seq = []
        for t in range(T):
            ht = self._graph_message(h[:, t], edge_index[:, t],
                                     edge_feat[:, t], edge_mask[:, t])
            seq.append(ht * node_mask[:, t].unsqueeze(-1).float())
        hs = torch.stack(seq, dim=1)                        # [B,T,N,D]
        # GRU over history for every node (shared weights)
        hg = hs.reshape(B * N, T, self.d)
        out, _ = self.gru(hg)
        hg = out.reshape(B, T, N, self.d)
        # ego history attention (eq. 20-21)
        ego = int(ego_index[0].item())
        e = hg[:, :, ego, :]                                # [B,T,D]
        w = torch.softmax(self.hist_score(e).squeeze(-1), dim=-1)
        context = (w.unsqueeze(-1) * e).sum(dim=1)          # [B,D]
        if self.domain_emb is not None and domain_id is not None:
            context = context + self.domain_emb(domain_id.long())
        # mode-conditioned decoder: CV path + learned residual
        me = self.mode_emb.unsqueeze(0).expand(B, -1, -1)   # [B,K,D]
        ctx = context.unsqueeze(1).expand(-1, self.k, -1)
        z = self.mode_gate(torch.cat([ctx, me], dim=-1)) + me
        res = self.ctrl(z).reshape(B, self.k, self.future_len, 2)
        res = torch.tanh(res) * self.res_scale
        ts = torch.arange(1, self.future_len + 1, dtype=node_feat.dtype,
                          device=node_feat.device) * self.dt
        if ego_vel_local is None:
            v0 = node_feat[:, -1, ego, 4].unsqueeze(1)
            base_x = v0 * ts.view(1, -1)
            base_z = torch.zeros_like(base_x)
        else:
            base_x = ego_vel_local[:, 0:1] * ts.view(1, -1)
            base_z = ego_vel_local[:, 1:2] * ts.view(1, -1)
        if ego_acc_local is not None:
            base_x = base_x + 0.5 * ego_acc_local[:, 0:1] * (ts.view(1, -1) ** 2)
            base_z = base_z + 0.5 * ego_acc_local[:, 1:2] * (ts.view(1, -1) ** 2)
        cv = torch.stack([base_x, base_z], dim=-1)
        traj = cv.unsqueeze(1) + res                        # [B,K,T,2]
        out = {"traj": traj, "logits": self.logits(context),
               "log_sigma": self.log_sigma(context).clamp(-6.0, 2.0),
               "context": context, "history_weight": w,
               "residual": res}
        if self.cov_head is not None:
            ls = self.cov_head(context).reshape(B, self.k, self.future_len, 2)
            # PSD/uncertainty growth: variance cannot shrink with horizon.
            ls = torch.cummax(ls, dim=2).values
            out["log_sigma_steps"] = ls.clamp(-6.0, 2.0)
        return out

