# -*- coding: utf-8 -*-
"""可行驶区域掩码（I5 的第三分量：drivable feasibility）。

参考文献（Multimodal Prediction-Driven Spatiotemporal Risk Field）把风险拆成三分量：
道路可行性 / 确定性动态 / 多模态预测。我们此前只做了后两个，缺"道路可行性"——
于是场会把风险铺到人行道、建筑、绿化带上，既影响可视化也让 `press` 指标虚高。

做法
----
1. 用 `lane_map` 的车道中心线点（世界坐标）把"可行驶走廊"栅格化：
   与任一车道点距离 ≤ `half_width_m` 的格点算可行驶；
2. 掩码做 `dilate_cells` 次膨胀（补上车道之间的缝隙与路口）；
3. 场 × 掩码：不可行驶区风险清零。

能力边界
--------
* 车道图**不覆盖路口内部**（waymo 的路口是 polygon 而不是 lane），所以路口会被判成
  "不可行驶"。用 `dilate_cells` 缓解，但仍会削掉一部分真实可行驶区域；
* 没有路缘石/隔离带语义，靠"离车道多远"近似。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def drivable_mask(grid: Dict[str, Any], lane_map, half_width_m: float = 3.5,
                  dilate_cells: int = 2) -> Optional[np.ndarray]:
    """返回 (nz, nx) 的布尔掩码；没有车道图时返回 None（调用方跳过，不猜）。"""
    if lane_map is None:
        return None
    nx, nz = int(grid["nx"]), int(grid["nz"])
    res = float(grid["res"])
    x0, z0 = float(grid["x0"]), float(grid["z0"])
    pts = []
    try:
        for l in (lane_map.lanes or {}).values():
            # 注意：`l.get("pts") or []` 对 ndarray 会抛 "truth value is ambiguous"，
            # 被下面的 except 吞掉后整个掩码变 None（实测踩过）。
            raw = l.get("pts")
            p = np.asarray(raw if raw is not None else [], dtype=np.float64)
            if len(p):
                pts.append(p[:, :2])
    except Exception:  # noqa: BLE001
        return None
    if not pts:
        return None
    P = np.concatenate(pts, axis=0)
    mask = np.zeros((nz, nx), dtype=bool)
    # 栅格化：把每个车道点周围 ±half_width 的格点置真（比逐格求最近距离快得多）
    r_cells = max(1, int(round(float(half_width_m) / res)))
    ix = np.round((P[:, 0] - x0) / res).astype(int)
    iz = np.round((P[:, 1] - z0) / res).astype(int)
    for dx in range(-r_cells, r_cells + 1):
        for dz in range(-r_cells, r_cells + 1):
            if dx * dx + dz * dz > r_cells * r_cells:
                continue
            xx = np.clip(ix + dx, 0, nx - 1)
            zz = np.clip(iz + dz, 0, nz - 1)
            mask[zz, xx] = True
    for _ in range(max(0, int(dilate_cells))):
        m = mask.copy()
        m[1:, :] |= mask[:-1, :]
        m[:-1, :] |= mask[1:, :]
        m[:, 1:] |= mask[:, :-1]
        m[:, :-1] |= mask[:, 1:]
        mask = m
    return mask


def apply_mask(field: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    f = np.asarray(field, dtype=np.float64)
    if mask is None:
        return f
    return np.where(np.asarray(mask, dtype=bool), f, 0.0)
