# -*- coding: utf-8 -*-
"""M1：异构图注意力（HGAT） + 时序 GRU 的场景编码器；M2：模态先验头。

图结构（与 `docs/method_v2.md` §1 对齐）
---------------------------------------
节点：agent（参与者）。可选 lane / occupancy 节点通过同一个 `GraphEncoder` 接入
（`node_type` 向量区分），没有对应数据时只跑 agent 节点——这一点在论文里要写明。
边：agent–agent 双向；关系类型 `rel` ∈ {同车道, 对向, 交叉, 其他}，
边特征 = 相对位姿/闭合速度/TTC/航向差。

计算：
    h_i^{(l+1)} = LN( h_i^{(l)} + Σ_r AGG_r( { LeakyReLU(a_rᵀ[W_r h_i || W_r h_j || E e_ij]) } ) )
时序：把每帧的 h_i 送 GRU，取最后隐状态作为该参与者的 64 维嵌入。
输出：`head` 把 h_i 映到 6 路模态先验（softmax）。

规模刻意做小（≤100k 参数）：319 条样本上只求"能学、能评、能接"，
不追求 SOTA；论文里的贡献是"把常数先验换成可学习先验"这件事本身。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

N_MODES = 6
REL_TYPES = 4


class HGATLayer(nn.Module):
    """按关系类型分头的一层图注意力（无 batch 维：整图一次前向）。"""

    def __init__(self, d_in: int, d_out: int, d_edge: int, rel_types: int = REL_TYPES,
                 heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.heads = int(heads)
        self.d_head = d_out // self.heads
        self.rel_types = int(rel_types)
        self.W = nn.ModuleList([nn.Linear(d_in, d_out, bias=False)
                                for _ in range(self.rel_types)])
        self.E = nn.Linear(d_edge, d_out, bias=False)
        self.a = nn.ParameterList([
            nn.Parameter(torch.zeros(self.heads, 2 * self.d_head)) for _ in range(self.rel_types)])
        self.ln = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Linear(d_in, d_out, bias=False)     # 残差投影（d_in≠d_out 时必需）
        nn.init.xavier_uniform_(self.a[0])

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_feat: torch.Tensor,
                rel: torch.Tensor) -> torch.Tensor:
        """x:[N,d_in]，edge_index:[2,E]，edge_feat:[E,d_edge]，rel:[E] → [N,d_out]。"""
        n = x.size(0)
        d_out = self.heads * self.d_head
        out = x.new_zeros(n, d_out)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            for r in range(self.rel_types):
                m = rel == r
                if not bool(m.any()):
                    continue
                h = self.W[r](x).view(n, self.heads, self.d_head)     # [N, heads, dh]
                ef = self.E(edge_feat[m]).view(-1, self.heads, self.d_head)
                hi = h[dst[m]]
                hj = h[src[m]] + ef
                cat = torch.cat([hi, hj], dim=-1)                      # [E_r, heads, 2dh]
                logit = F.leaky_relu((cat * self.a[r].unsqueeze(0)).sum(-1), 0.2)
                # scatter-softmax：按目标节点归一
                agg = torch.zeros(n, self.heads, dtype=logit.dtype)
                agg.index_add_(0, dst[m], logit)
                logit = logit - agg[dst[m]]
                w = torch.exp(logit - logit.max().detach())
                wsum = torch.zeros(n, self.heads, dtype=w.dtype)
                wsum.index_add_(0, dst[m], w)
                w = w / (wsum[dst[m]] + 1e-9)
                msg = (w.unsqueeze(-1) * hj).view(-1, d_out)
                out.index_add_(0, dst[m], msg)
        out = self.drop(out)
        return self.ln(out + self.res(x))


class GraphEncoder(nn.Module):
    """两层 HGAT：d_in → d → d。"""

    def __init__(self, d_in: int, d: int = 64, d_edge: int = 8, heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.l1 = HGATLayer(d_in, d, d_edge, heads=heads, dropout=dropout)
        self.l2 = HGATLayer(d, d, d_edge, heads=heads, dropout=dropout)

    def forward(self, x, edge_index, edge_feat, rel):
        h = self.l1(x, edge_index, edge_feat, rel)
        h = h + self.l2(h, edge_index, edge_feat, rel)
        return h


class AVFNet(nn.Module):
    """M1 + M2：历史图序列 → 参与者嵌入 → 6 路模态先验。"""

    def __init__(self, d_in: int = 12, d: int = 64, d_edge: int = 8, heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.enc = GraphEncoder(d_in, d, d_edge, heads, dropout)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(d, N_MODES))
        self.d = d

    def forward(self, seq: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
                node_mask: torch.Tensor) -> torch.Tensor:
        """seq：T 帧的 (x, edge_index, edge_feat, rel)；node_mask:[T,N] 该帧是否存在。

        返回 [N, 6] 的 logits（只对最后一帧存在的节点有意义）。
        """
        hs = []
        for (x, ei, ef, rel) in seq:
            h = self.enc(x, ei, ef, rel) if x.size(0) else x.new_zeros(0, self.d)
            hs.append(h)
        T = len(hs)
        N = max(h.size(0) for h in hs)
        padded = hs[0].new_zeros(N, T, self.d)
        for t, h in enumerate(hs):
            padded[:h.size(0), t] = h
        out, _ = self.gru(padded)                        # [N,T,d]（batch_first）
        return self.head(out[:, -1, :])


def make_graph(nodes: List[Dict[str, Any]], edges: Optional[List[Dict[str, Any]]] = None
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """把字典列表变成张量（与 `avf_net.dataset` 的字段约定一致）。"""
    if not nodes:
        return (torch.zeros(0, 12), torch.zeros(2, 0, dtype=torch.long),
                torch.zeros(0, 8), torch.zeros(0, dtype=torch.long))
    x = torch.tensor([n["x"] for n in nodes], dtype=torch.float32)
    if not edges:
        return (x, torch.zeros(2, 0, dtype=torch.long), torch.zeros(0, 8),
                torch.zeros(0, dtype=torch.long))
    ei = torch.tensor([[e["src"] for e in edges], [e["dst"] for e in edges]], dtype=torch.long)
    ef = torch.tensor([e["f"] for e in edges], dtype=torch.float32)
    rel = torch.tensor([e["rel"] for e in edges], dtype=torch.long)
    return x, ei, ef, rel


def encode_graph(model: AVFNet, seq_nodes: List[List[Dict[str, Any]]],
                 seq_edges: List[List[Dict[str, Any]]]) -> torch.Tensor:
    """推理便捷入口：返回最后一帧各节点的 6 路 logits。"""
    model.eval()
    seq = [make_graph(n, e) for n, e in zip(seq_nodes, seq_edges)]
    with torch.no_grad():
        return model(seq, None)
