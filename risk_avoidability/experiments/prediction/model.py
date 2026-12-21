# -*- coding: utf-8 -*-
"""多模态轨迹预测器（Stage 2，独立于 `gnn_model.py` 的 CollisionGNN）。

结构（小型 VectorNet 风格，CPU 可训）：
  节点 MLP → 逐帧关系注意力（边特征参与打分）→ 逐节点 GRU → ego 上下文
  → K 个模态锚点 + 各自残差头 → [K, Tf, 2]（局部归一化坐标）
  → 模态概率头输出 **K+1** 路 logits（最后一路是未知/拒绝）

为什么是 K+1 路
---------------
`Σp_k + p_u = 1` 用一次 softmax 精确成立；p_u 不是拍脑袋常数，而是**可训练**的拒绝头，
再在验证集上做校准（见 `calibration.py`）。截断低概率模态时，把被截断的质量并入 p_u，
并记录 `truncated_mass`，不允许质量消失。

坐标系：输出是 `Normalizer` 下的局部坐标（单位 = scale_m 米），
反变换由 `predictor.predict()` 统一完成，模型本身不碰世界坐标。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_FORMAT = "avf-multimodal/1.0.0"
MODEL_TYPE = "gnn_multimodal"


def _mlp(d_in: int, d_out: int, dropout: float = 0.1) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU(), nn.Dropout(dropout))


class RelationAttention(nn.Module):
    """逐帧关系注意力：score = MLP([h_i, h_j, e_ij])，mask 掉缺边/缺节点。"""

    def __init__(self, d: int, d_edge: int, dropout: float = 0.1):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(2 * d + d_edge, d), nn.ReLU(),
                                   nn.Linear(d, 1))
        self.msg = _mlp(d + d_edge, d, dropout)
        self.out = _mlp(d, d, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_feat, edge_mask, node_mask):
        """h:[B,N,D] edge_index:[B,2,E] edge_feat:[B,E,Fe] mask:[B,E] node_mask:[B,N]"""
        B, N, D = h.shape
        E = edge_index.size(-1)
        src = edge_index[:, 0].reshape(B, 1, E).expand(B, N, E)
        dst = edge_index[:, 1].reshape(B, 1, E).expand(B, N, E)
        hi = h.gather(1, src.reshape(B, -1).unsqueeze(-1).expand(B, -1, D)).reshape(B, N, E, D)
        hj = h.gather(1, dst.reshape(B, -1).unsqueeze(-1).expand(B, -1, D)).reshape(B, N, E, D)
        ef = edge_feat.unsqueeze(1).expand(B, N, E, edge_feat.size(-1))
        logit = self.score(torch.cat([hi, hj, ef], dim=-1)).squeeze(-1)   # [B,N,E]
        mask = edge_mask.unsqueeze(1) & node_mask.unsqueeze(-1)           # 目标节点可见
        logit = logit.masked_fill(~mask, -1e4)
        w = torch.softmax(logit, dim=-1) * mask.float()
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-6)
        msg = self.msg(torch.cat([hi, ef], dim=-1))                        # [B,N,E,D]
        agg = (w.unsqueeze(-1) * msg).sum(dim=2)
        return self.out(h + self.drop(agg)) * node_mask.unsqueeze(-1).float()


class MultimodalTrajectoryNet(nn.Module):
    def __init__(self, d_node: int = 14, d_edge: int = 8, d: int = 64, k_modes: int = 6,
                 future_len: int = 25, dropout: float = 0.1):
        super().__init__()
        self.d = int(d)
        self.k = int(k_modes)
        self.future_len = int(future_len)
        self.node_in = _mlp(d_node, d, dropout)
        self.attn = RelationAttention(d, d_edge, dropout)
        self.gru = nn.GRU(d, d, batch_first=True)
        # 模态锚点：K 条不同的"运动先验"：航向扇形 + 速度剖面，并显式包含
        # 一条“直行慢/停车”模态（旧版 K 条全是同一速度斜坡，无法表示制动停车）。
        ang = torch.linspace(-math.pi / 4, math.pi / 4, steps=max(2, self.k))
        spd = torch.linspace(1.0, 0.45, steps=max(2, self.k))
        base = torch.stack([torch.sin(ang) * spd, torch.cos(ang) * spd], dim=-1)   # [K,2]
        base[int(self.k) // 2] = torch.tensor([0.0, 0.25])   # 直行慢/停车候选
        anchors = base.unsqueeze(1) * torch.linspace(0.15, 1.0, steps=self.future_len
                                                    ).view(1, -1, 1)
        self.anchor = nn.Parameter(anchors)          # [K,Tf,2] 单位：scale_m 米
        self.mode_emb = nn.Parameter(torch.randn(self.k, d) * 0.1)
        self.dec = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.ReLU(),
                                 nn.Linear(2 * d, self.future_len * 2))
        self.sigma = nn.Linear(d, self.k)
        self.cls = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, self.k + 1))

    def forward(self, node_feat, node_mask, edge_index, edge_feat, edge_mask,
                ego_index: torch.Tensor) -> Dict[str, torch.Tensor]:
        """node_feat:[B,T,N,F] … ego_index:[B]（每个样本的 ego 在 N 维的位置）。"""
        B, T, N, _ = node_feat.shape
        h = self.node_in(node_feat)
        hs = []
        for t in range(T):
            hs.append(self.attn(h[:, t], edge_index[:, t], edge_feat[:, t],
                                edge_mask[:, t], node_mask[:, t]))
        seq = torch.stack(hs, dim=1)                       # [B,T,N,D]
        seq = seq * node_mask.unsqueeze(-1).float()
        # 逐节点过 GRU：把 (B,N) 当 batch，T 当序列
        flat = seq.permute(0, 2, 1, 3).reshape(B * N, T, self.d)
        out, _ = self.gru(flat)
        ctx = out[:, -1].reshape(B, N, self.d)
        ego = ctx.gather(1, ego_index.view(B, 1, 1).expand(B, 1, self.d)).squeeze(1)  # [B,D]
        e = ego.unsqueeze(1) + self.mode_emb.unsqueeze(0)          # [B,K,D]
        z = torch.cat([ego.unsqueeze(1).expand(-1, self.k, -1), e], dim=-1)
        res = self.dec(z).reshape(B, self.k, self.future_len, 2)
        traj = self.anchor.unsqueeze(0) + 0.7 * torch.tanh(res)
        return {"traj": traj, "logits": self.cls(ego), "log_sigma": self.sigma(ego)}


@dataclass
class ModelSpec:
    d_node: int = 14
    d_edge: int = 8
    d: int = 64
    k_modes: int = 6
    future_len: int = 25
    dropout: float = 0.1


def build_model(spec: Optional[ModelSpec] = None) -> MultimodalTrajectoryNet:
    s = spec or ModelSpec()
    return MultimodalTrajectoryNet(d_node=s.d_node, d_edge=s.d_edge, d=s.d,
                                   k_modes=s.k_modes, future_len=s.future_len,
                                   dropout=s.dropout)


def model_signature(model: MultimodalTrajectoryNet) -> Dict[str, Any]:
    return {"format": MODEL_FORMAT, "type": MODEL_TYPE, "d": model.d,
            "k_modes": model.k, "future_len": model.future_len,
            "n_params": int(sum(p.numel() for p in model.parameters()))}
