# -*- coding: utf-8 -*-
"""QTP：分位数轨迹预测器（Quantile Trajectory Predictor）。

与 v8（Graph-GRU + CTRV + 混合 NLL）的区别——以及为什么要换
----------------------------------------------------------
v8 的文件头自承是 "RiskNet/MTP-GO style"：逐帧图消息传递 + GRU + 高斯混合 NLL。
它的不确定性是**参数化**的：一个学出来的 σ（或对角协方差），在训练分布上最大化
似然，没有任何覆盖率保证。下游 03 的"保守可证性"却完全建立在这个 σ 上，于是
整条链路的"可证"只是名义上的。

本模型把不确定性建模换成**分位数回归**：

* 解码头直接输出每个模态、每个时间步、每个坐标轴的一组分位数
  `{q_lo, q_med, q_hi}`（默认 α/2, 0.5, 1−α/2），用 pinball loss 训练。
  分位数回归是**分布无关**的：不假设高斯、不假设同方差，区间宽度天然随
  场景难度与时域伸缩。
* 这正好与 `conformal.py` 配成 **CQR**（conformalized quantile regression）：
  用分位数区间当基础预测器，再用共形残差把它校准到有限样本覆盖。CQR 的区间
  是**自适应**的（逐样本伸缩），比"单一 σ 乘一个全局 q̂"显著更紧，而覆盖保证
  同样成立。

骨干也刻意做得和 v8 不同且更省：
* 历史用**空洞时序卷积**（dilated TCN）一次性编码，不做逐帧循环；
* 邻居交互用**单层多头交叉注意力**（ego 作 query，邻居作 key/value），
  不做迭代消息传递。两者都是 O(1) 深度，CPU 上比 Graph-GRU 快一个量级。
* 模态由可学习 query 向量产生（类似 DETR 的 object query），不用固定锚点。

输出的 `q_med` 作为均值轨迹，`(q_hi−q_lo)/2` 折算成等效 σ 供下游几何积分使用。

残差为什么要按**米**而不是按归一化单位限幅
------------------------------------------
轨迹在送进网络前会除以 `scale_m`（≈1.2·v·T）做归一化。若残差写成
`tanh(x)·0.5`（归一化单位），它的物理幅度就随速度放大：实测 inD/rounD 的
scale_m≈22 m（残差上限 ±11 m，尚可），而 highD/exiD 的 scale_m≈117/124 m
→ 残差上限达 **±58 m**。在 CV 几乎精确的高速直行场景里给模型 ±58 m 的自由度，
结果就是学出来的修正量纯属噪声：首版 QTP 在 highD 上 minADE 0.521 m，
反而**不如** CV 的 0.250 m。

因此改为固定的米制上限 `max_residual_m`（默认 6 m），再按各样本的 scale_m
换算回归一化单位。这给了正确的归纳偏置：CV 是强基线，网络只做有界修正。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_FORMAT_QTP = "avf-quantile-trajectory/1.0.0"
MODEL_TYPE_QTP = "quantile_tcn_attn"
DEFAULT_QUANTILES = (0.05, 0.5, 0.95)


class TemporalBlock(nn.Module):
    """因果空洞卷积块（残差）。"""

    def __init__(self, d: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.pad = 2 * dilation
        self.conv1 = nn.Conv1d(d, d, 3, dilation=dilation)
        self.conv2 = nn.Conv1d(d, d, 3, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):                      # x:[B,D,T]
        y = F.relu(self.conv1(F.pad(x, (self.pad, 0))))
        y = self.drop(y)
        y = F.relu(self.conv2(F.pad(y, (self.pad, 0))))
        y = self.drop(y)
        out = (x + y).transpose(1, 2)
        return self.norm(out).transpose(1, 2)


class QuantileTrajectoryPredictor(nn.Module):
    def __init__(self, d_node: int = 14, d_edge: int = 8, d: int = 64,
                 k_modes: int = 6, future_len: int = 15, dt: float = 0.2,
                 quantiles: Tuple[float, ...] = DEFAULT_QUANTILES,
                 n_heads: int = 4, dropout: float = 0.1, n_domains: int = 0,
                 max_residual_m: float = 6.0, refinement_width: int = 0):
        super().__init__()
        self.d, self.k = int(d), int(k_modes)
        self.future_len, self.dt = int(future_len), float(dt)
        self.quantiles = tuple(float(q) for q in quantiles)
        self.nq = len(self.quantiles)
        self.node_in = nn.Sequential(nn.Linear(d_node, d), nn.ReLU(), nn.Dropout(dropout))
        self.tcn = nn.ModuleList([TemporalBlock(d, 2 ** i, dropout) for i in range(3)])
        self.edge_in = nn.Sequential(nn.Linear(d + d_edge, d), nn.ReLU())
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.fuse = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.LayerNorm(d))
        # 模态 query（DETR 式），不是固定锚点
        self.mode_q = nn.Parameter(torch.randn(self.k, d) * 0.1)
        self.mode_mix = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, d))
        # 每个模态输出 [T, 2, nq] 的分位数（相对 CV 基线的残差）
        self.head = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(),
                                  nn.Linear(2 * d, self.future_len * 2 * self.nq))
        self.logits = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, self.k + 1))
        self.n_domains = int(n_domains)
        self.domain_emb = nn.Embedding(self.n_domains, d) if self.n_domains > 0 else None
        if self.domain_emb is not None:
            nn.init.zeros_(self.domain_emb.weight)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.max_residual_m = float(max_residual_m)
        self.refinement = None
        if refinement_width:
            from .qtp_refinement import MotionRefinement
            self.refinement = MotionRefinement(d, self.future_len, refinement_width)

    @classmethod
    def from_signature(cls, signature):
        if signature.get("decoder") == "velocity_v1":
            from .qtp_velocity import VelocityQTP
            return VelocityQTP(signature["variant"])
        return cls(d_node=signature.get("node_dim", 14), d=signature.get("d", 64),
                   k_modes=signature.get("k_modes", 6), future_len=signature.get("future_len", 15),
                   dt=signature.get("dt", 0.2), quantiles=signature.get("quantiles", DEFAULT_QUANTILES),
                   n_heads=signature.get("heads", 4), n_domains=signature.get("domains", 0),
                   max_residual_m=signature.get("max_residual_m", 6.0),
                   refinement_width=signature.get("refinement_width", 0))

    def forward(self, node_feat, node_mask, edge_index, edge_feat, edge_mask,
                ego_index, ego_vel_local=None, ego_acc_local=None, domain_id=None,
                scale_m=None):
        B, T, N, _ = node_feat.shape
        # graph_builder._sorted_tracks 把 ego 排到第 0 位，所以整个 batch 的
        # ego_index 恒为 0；这里显式断言，避免将来排序规则变了之后静默取错节点。
        if ego_index.numel() > 1:
            assert int(ego_index.min()) == int(ego_index.max()), \
                "batch 内 ego_index 不一致，不能用单一索引取 ego 节点"
        ego = int(ego_index.reshape(-1)[0].item())
        h = self.node_in(node_feat)                              # [B,T,N,D]
        # --- 时序：对每个节点做因果 TCN，取最后一步
        hh = h.permute(0, 2, 3, 1).reshape(B * N, self.d, T)
        for blk in self.tcn:
            hh = blk(hh)
        hn = hh[:, :, -1].reshape(B, N, self.d)                  # [B,N,D]
        # --- 交互：ego 作 query 对邻居做一次交叉注意力
        last_e = edge_feat[:, -1]                                # [B,E,De]
        src, dst = edge_index[:, -1, 0], edge_index[:, -1, 1]
        E = src.size(-1)
        hsrc = hn.gather(1, src.reshape(B, E, 1).expand(B, E, self.d))
        msg = self.edge_in(torch.cat([hsrc, last_e], dim=-1))    # [B,E,D]
        # 只保留指向 ego 的边
        to_ego = (dst == ego) & edge_mask[:, -1].bool()
        kpm = ~to_ego
        # 全被 mask 掉时 MultiheadAttention 会出 NaN：至少放开一个位置
        all_masked = kpm.all(dim=1)
        if bool(all_masked.any()):
            kpm = kpm.clone()
            kpm[all_masked, 0] = False
        q = hn[:, ego].unsqueeze(1)                              # [B,1,D]
        ctxv, _ = self.attn(q, msg, msg, key_padding_mask=kpm)
        ctxv = ctxv.squeeze(1)
        ctxv = torch.nan_to_num(ctxv)
        context = self.fuse(torch.cat([hn[:, ego], ctxv], dim=-1))
        if self.domain_emb is not None and domain_id is not None:
            context = context + self.domain_emb(domain_id.long())
        # --- 解码：模态 query + CV 基线 + 分位数残差
        me = self.mode_q.unsqueeze(0).expand(B, -1, -1)
        cc = context.unsqueeze(1).expand(-1, self.k, -1)
        z = self.mode_mix(torch.cat([cc, me], dim=-1)) + me
        res = self.head(z).reshape(B, self.k, self.future_len, 2, self.nq)
        # 残差按**米**限幅后换算回归一化单位（见模块说明）
        if scale_m is None:
            lim = torch.full((B,), self.max_residual_m / 20.0, dtype=res.dtype,
                             device=res.device)
        else:
            lim = self.max_residual_m / scale_m.clamp_min(1e-3).to(res.dtype)
        res = torch.tanh(res) * lim.view(B, 1, 1, 1, 1)
        ts = torch.arange(1, self.future_len + 1, dtype=node_feat.dtype,
                          device=node_feat.device) * self.dt
        if ego_vel_local is None:
            v0 = node_feat[:, -1, ego, 4].unsqueeze(1)
            bx, bz = v0 * ts.view(1, -1), torch.zeros_like(v0 * ts.view(1, -1))
        else:
            bx = ego_vel_local[:, 0:1] * ts.view(1, -1)
            bz = ego_vel_local[:, 1:2] * ts.view(1, -1)
        if ego_acc_local is not None:
            bx = bx + 0.5 * ego_acc_local[:, 0:1] * ts.view(1, -1) ** 2
            bz = bz + 0.5 * ego_acc_local[:, 1:2] * ts.view(1, -1) ** 2
        cv = torch.stack([bx, bz], dim=-1).unsqueeze(1).unsqueeze(-1)  # [B,1,T,2,1]
        qt = cv + res                                            # [B,K,T,2,Q]
        # 单调性：分位数必须非降，否则区间无意义
        qt, _ = torch.sort(qt, dim=-1)
        logits = self.logits(context)
        if self.refinement is not None:
            scale = scale_m if scale_m is not None else qt.new_full((B,), 20.0)
            velocity = ego_vel_local if ego_vel_local is not None else torch.stack(
                (v0, torch.zeros_like(v0)), dim=-1).reshape(B, 2)
            motion = self.refinement.history_features(node_feat, node_mask, ego, velocity, scale)
            return self.refinement(context, motion, qt, logits, cv[:, 0, :, :, 0], scale)
        return {"quantiles": qt, "logits": logits, "context": context}


def pinball_loss(pred_q: torch.Tensor, target: torch.Tensor,
                 quantiles: Tuple[float, ...]) -> torch.Tensor:
    """pinball（分位数）损失。pred_q:[...,Q]，target:[...]（在最后一维广播）。"""
    t = target.unsqueeze(-1)
    e = t - pred_q
    qs = torch.tensor(quantiles, dtype=pred_q.dtype, device=pred_q.device)
    return torch.maximum(qs * e, (qs - 1.0) * e).mean()


def mixture_pinball(out: Dict[str, torch.Tensor], gt: torch.Tensor,
                    quantiles: Tuple[float, ...], p_unknown_target=None
                    ) -> Dict[str, torch.Tensor]:
    """赢者通吃的分位数损失 + 模态分类 + 未知分支。

    用中位数通道选最优模态（min-FDE 口径），只对该模态回传分位数损失，
    避免所有模态塌缩到同一条轨迹。
    """
    qt = out["quantiles"]                       # [B,K,T,2,Q]
    B, K, T, _, Q = qt.shape
    med = qt[..., Q // 2]                       # [B,K,T,2]
    d = torch.linalg.norm(med - gt.unsqueeze(1), dim=-1)        # [B,K,T]
    best = torch.argmin(d.mean(dim=-1), dim=1)                  # [B]
    idx = best.view(B, 1, 1, 1, 1).expand(B, 1, T, 2, Q)
    qb = qt.gather(1, idx).squeeze(1)                           # [B,T,2,Q]
    l_q = pinball_loss(qb, gt, quantiles)
    logits = out["logits"]
    l_cls = F.cross_entropy(logits[:, :K], best)
    loss = l_q + 0.2 * l_cls
    extra = {"pinball": l_q.detach(), "cls": l_cls.detach()}
    if p_unknown_target is not None:
        # 用"未知 logit 减去已知项的 logsumexp"作为二分类 logit：
        # 它正好等于 logit(p_u)，于是 BCE 的目标就是让 p_u 逼近经验 miss 率。
        known_lse = torch.logsumexp(logits[:, :K], dim=-1)
        l_u = F.binary_cross_entropy_with_logits(logits[:, -1] - known_lse,
                                                 p_unknown_target)
        loss = loss + 0.5 * l_u
        extra["unknown"] = l_u.detach()
    return {"loss": loss, **extra}
