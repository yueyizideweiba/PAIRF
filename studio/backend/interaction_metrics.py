# -*- coding: utf-8 -*-
"""交互层面的度量：PET（后侵入时间）与 Coverage@q。

为什么补这两个
--------------
1. **PET**：文献里的冲突度量族（TTC / THW / PET / DRAC）中我们只缺它。
   它的用法是**标签/后验评判**，不是预测分数——PET 由**两条实际轨迹**算出，
   所以在评测里它适合当"冲突强度"的替代标签（PET 越小越危险），
   而不是拿未来轨迹去当特征（那是泄漏）。
2. **Coverage@q**：Multimodal Risk Field 那篇的指标——"得分最高的 q% 样本
   覆盖了多少比例的正样本"。预警系统真正关心的是**预警预算**下的召回，
   AP/AUROC 不直接回答这个问题。

PET 的定义（本实现）
--------------------
两条轨迹上，若存在一对时刻 (t1, t2) 使两车中心距 < `clearance_m`，则
`|t1 - t2|` 是一个"后侵入时间候选"；PET 取所有候选的最小值。
若两车**同时**占据同一区域（|t1-t2| < 1 帧），视为碰撞，PET 记 0。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def pet_of_pair(poses_a: Sequence[np.ndarray], poses_b: Sequence[np.ndarray],
                fps: float = 10.0, clearance_m: float = 2.5,
                collision_eps_frames: float = 1.0) -> Optional[float]:
    """两车轨迹序列 → PET（秒）。返回 None 表示整段都没有进入 `clearance_m`。

    `poses_a/b`：等长或不等长的位姿列表（4x4 或 (3,) 中心点都行）。
    """
    def _c(p):
        a = np.asarray(p, dtype=np.float64)
        return a[:3, 3] if a.ndim == 2 else a.reshape(-1)[:3]

    if not poses_a or not poses_b:
        return None
    A = np.stack([_c(p) for p in poses_a], axis=0)
    B = np.stack([_c(p) for p in poses_b], axis=0)
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)   # (Na, Nb)
    close = d < float(clearance_m)
    if not close.any():
        return None
    ia, ib = np.nonzero(close)
    dt_frames = np.abs(ia - ib).astype(np.float64)
    if float(dt_frames.min()) <= float(collision_eps_frames):
        return 0.0
    return float(dt_frames.min()) / max(1e-6, float(fps))


def coverage_at_q(scores: Sequence[float], labels: Sequence[int],
                  q: float = 0.1) -> Optional[float]:
    """得分最高的 q 比例样本，覆盖了多少比例的正样本。

    预算口径：q=0.05 表示"只允许看 5% 的帧"。与 AP 不同，它直接回答
    "预警预算有限时能抓到多少"。
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int8)
    n = len(s)
    if n == 0 or y.sum() == 0:
        return None
    k = max(1, int(round(float(q) * n)))
    idx = np.argsort(-s, kind="mergesort")[:k]
    return float(y[idx].sum()) / float(y.sum())


def drac(closing_speed_mps: float, gap_m: float) -> Optional[float]:
    """DRAC（所需减速度）= v²/(2d)；闭速为 0 或距离非正时返回 None。

    与 `phase_zones.min_required_deceleration` 的区别：那个是**二分精确解**
    （含反应时间与制动建立），这里是文献里的一阶近似，只用于与文献数值对照。
    """
    v = float(closing_speed_mps)
    d = float(gap_m)
    if v <= 0.0 or d <= 0.0:
        return None
    return v * v / (2.0 * d)
