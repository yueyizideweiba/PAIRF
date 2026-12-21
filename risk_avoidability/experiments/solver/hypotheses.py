# -*- coding: utf-8 -*-
"""把预测输出变成求解器可消费的轨迹假设（Stage 3）。

每个参与者：
  * 每个已知模态 → 一条 `TrajectoryHypothesis`（prob=p_k，sigma 来自预测）；
  * 遮挡幽灵 → 单独作为 `source="ghost"` 的假设（prob=来源质量×权重）；
  * 未知质量 p_u 不变成"幽灵轨迹"，而是以 `r_u` 进入 P_hit（保守上界）。

时间对齐：预测的 dt/horizon 可能与求解器不同，统一线性重采样到求解器时间网格。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .types import TrajectoryHypothesis


def resample_xy(xy: Sequence[Sequence[float]], src_dt: float, dst_dt: float,
                n_dst: int) -> List[List[float]]:
    """按时间线性重采样到 dst 网格（1..n_dst 步）。"""
    p = np.asarray(xy, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] == 0:
        raise ValueError("轨迹形状非法")
    src_t = (np.arange(p.shape[0]) + 1.0) * float(src_dt)
    dst_t = (np.arange(int(n_dst)) + 1.0) * float(dst_dt)
    out = np.stack([np.interp(dst_t, src_t, p[:, 0]),
                    np.interp(dst_t, src_t, p[:, 1])], axis=1)
    return out.tolist()


def _initial_yaw(xy: Sequence[Sequence[float]], fallback: float = 0.0) -> float:
    """用轨迹前两点的方向估初始航向（与 `analytic_contact._yaw_series` 同口径）。"""
    p = np.asarray(xy, dtype=np.float64)
    if p.shape[0] >= 2:
        dx, dz = p[1, 0] - p[0, 0], p[1, 1] - p[0, 1]
        if dx * dx + dz * dz > 1e-12:
            return float(math.atan2(dx, dz))
    return float(fallback)


def from_batch(batch, agent_id: int, cls: str, dimensions: Sequence[float],
               solver_dt: float, n_steps: int, yaw0: float = 0.0
               ) -> Tuple[List[TrajectoryHypothesis], float]:
    """`PredictionBatch` → (已知模态假设, p_u)。幽灵走独立 `from_ghosts()`。

    `provenance` 里必须带上 `yaw0` 与 `cov_profile`——解析接触概率
    (`analytic_contact.mode_contact_probability`) 从这里取他车的初始航向与逐步
    协方差，取不到就分别退化成 **yaw=0（朝北）** 和各向同性 σ。

    yaw0 缺失曾是一个会系统性虚报风险的真 bug：`_yaw_series` 只在第 0 步用
    fallback，于是 highD 上一辆沿 −x 行驶的 16.88 m 半挂在 t=0 被摆成横跨车道的
    一堵墙，邻车道正常并行的主车被算出 P_hit≈1.0，整段窗口误判"不可规避"。
    `outputs/risk_field.py` 一直传的是 `st.yaw`，所以风险场与求解器会对不上。
    """
    out: List[TrajectoryHypothesis] = []
    for m in batch.modes:
        xy = resample_xy(m.xy, batch.dt, solver_dt, n_steps)
        prof = None
        meta = getattr(m, "meta", None)
        if meta:
            prof = ((meta or {}).get("cov_profile") or {}).get("cov")
        out.append(TrajectoryHypothesis(
            hypothesis_id="mode%d" % int(m.mode_id), source="mode", xy=xy,
            prob=float(m.prob), agent_id=int(agent_id), cls=str(cls),
            dimensions=(float(dimensions[0]), float(dimensions[1]), float(dimensions[2])),
            sigma_m=float(m.sigma_m),
            provenance={"checkpoint_id": batch.checkpoint_id,
                        "mode_id": int(m.mode_id), "yaw0": float(yaw0),
                        "cov_profile": prof}))
    return out, float(batch.p_unknown)


_GHOST_DIMS = {"pedestrian": (0.6, 1.7, 0.6), "vru": (0.6, 1.7, 0.6),
               "truck": (2.5, 3.2, 8.0), "large_vehicle": (2.5, 3.2, 8.0),
               "bus": (2.5, 3.2, 10.0)}


def from_ghosts(ghost_payload: Optional[Dict[str, Any]], solver_dt: float,
                n_steps: int, src_dt: Optional[float] = None
                ) -> List[TrajectoryHypothesis]:
    """幽灵来源 → 独立伪参与者假设。

    每个遮挡来源一个 pseudo agent（负 id），同一来源的多个幽灵假设共享该来源质量；
    `p_u` 由求解器设为 0（幽灵质量已经由 ego 的 p_u 预算给出，不能再按参与者
    p_u 重复计一次）。没有幽灵时返回空列表。
    """
    if not ghost_payload:
        return []
    sd = float(src_dt if src_dt is not None else solver_dt)
    source_ids: Dict[str, int] = {}
    out: List[TrajectoryHypothesis] = []
    for h in ghost_payload.get("hypotheses") or []:
        sid = str(h.get("source_id") or h.get("ghost_id") or "ghost")
        if sid not in source_ids:
            source_ids[sid] = -1000 - len(source_ids)
        cls = str(h.get("class") or "vehicle")
        dims = _GHOST_DIMS.get(cls, (2.0, 1.6, 4.5))
        try:
            xy = resample_xy(h["xy"], sd, solver_dt, n_steps)
        except Exception:  # noqa: BLE001
            continue
        out.append(TrajectoryHypothesis(
            hypothesis_id=str(h.get("ghost_id") or sid),
            source="ghost", xy=xy, prob=float(h.get("prob", 0.0)),
            agent_id=int(source_ids[sid]), cls=cls, dimensions=dims,
            sigma_m=0.4,
            provenance={"source_id": sid,
                        # 幽灵没有观测航向：用轨迹首段方向定初始航向，仍好过
                        # 默认的"朝北"（见 from_batch 里关于 yaw0 的说明）。
                        "yaw0": _initial_yaw(xy, float(h.get("yaw0", 0.0))),
                        "first_visible_frame": h.get("first_visible_frame"),
                        "calibrated": h.get("calibrated"),
                        "calibration_id": h.get("calibration_id")}))
    return out


def group(hyps: Iterable[TrajectoryHypothesis]) -> Dict[int, List[TrajectoryHypothesis]]:
    out: Dict[int, List[TrajectoryHypothesis]] = {}
    for h in hyps:
        out.setdefault(int(h.agent_id), []).append(h)
    return out


def degenerate_mode_count(hyps: Sequence[TrajectoryHypothesis]) -> int:
    return sum(1 for h in hyps if h.degenerate)
