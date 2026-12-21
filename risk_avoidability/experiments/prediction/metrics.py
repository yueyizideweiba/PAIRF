# -*- coding: utf-8 -*-
"""预测评测指标（Stage 2）：ADE/FDE、miss、mixture NLL、覆盖率、p_u 质量。

规则：
* 所有指标都在**世界坐标 (x,z)** 上算，单位米；
* 样本不足（n < `min_n`）时返回 `available=False` + 原因，不给"看起来精确"的小数；
* 不把 smoke 指标当论文结果：调用方必须带 `n`、`split` 与 `note` 一起展示。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np


def _arr(xy) -> np.ndarray:
    a = np.asarray(xy, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("轨迹必须是 [T,2]")
    if not np.all(np.isfinite(a)):
        raise ValueError("轨迹含 NaN/Inf")
    return a


def ade(pred_xy, gt_xy) -> float:
    a, b = _arr(pred_xy), _arr(gt_xy)
    if a.shape != b.shape:
        raise ValueError("ADE 形状不一致 %s vs %s" % (a.shape, b.shape))
    return float(np.mean(np.linalg.norm(a - b, axis=1)))


def fde(pred_xy, gt_xy) -> float:
    a, b = _arr(pred_xy), _arr(gt_xy)
    return float(np.linalg.norm(a[-1] - b[-1]))


def min_ade_fde(modes: Sequence[Dict[str, Any]], gt_xy) -> Dict[str, float]:
    """对每条模态算 ADE/FDE，取最小；同时返回最优模态 id。"""
    if not modes:
        raise ValueError("没有模态")
    rows = []
    for m in modes:
        rows.append((ade(m["xy"], gt_xy), fde(m["xy"], gt_xy), int(m.get("mode_id", 0))))
    b = min(rows, key=lambda r: r[0])
    end = min(rows, key=lambda r: r[1])
    return {"min_ade": b[0], "min_fde": end[1], "best_mode": b[2],
            "fde_at_min_ade": b[1], "best_endpoint_mode": end[2]}


def miss_rate(min_fde_values: Sequence[float], threshold_m: float = 2.0) -> float:
    v = np.asarray([float(x) for x in min_fde_values], dtype=np.float64)
    if v.size == 0:
        return float("nan")
    return float(np.mean(v > float(threshold_m)))


def mixture_nll(modes: Sequence[Dict[str, Any]], gt_xy, sigma_floor: float = 0.3) -> float:
    """GT 在混合高斯下的负对数似然（各模态各时刻独立、方差 σ²）。

    σ 取模态自带 `sigma_m`；没有就退到 `sigma_floor`。只用于"适用时"的相对比较。
    """
    g = _arr(gt_xy)
    logps = []
    for m in modes:
        p = float(m.get("prob", 0.0))
        if p <= 0:
            continue
        a = _arr(m["xy"])
        s = max(float(sigma_floor), float(m.get("sigma_m") or sigma_floor))
        d2 = np.sum((a - g) ** 2, axis=1)
        ll = -0.5 * d2 / (s * s) - np.log(s) - 0.5 * math.log(2 * math.pi)
        logps.append(math.log(p) + float(np.sum(ll)))
    if not logps:
        return float("nan")
    mx = max(logps)
    return float(-(mx + math.log(sum(math.exp(v - mx) for v in logps))))


def coverage(modes: Sequence[Dict[str, Any]], gt_xy, radius_m: float = 2.0) -> float:
    """覆盖率：GT 末点落在某条模态末点 `radius_m` 内的模态概率质量之和。"""
    g = _arr(gt_xy)
    total = 0.0
    for m in modes:
        a = _arr(m["xy"])
        if float(np.linalg.norm(a[-1] - g[-1])) <= float(radius_m):
            total += float(m.get("prob", 0.0))
    return float(min(1.0, total))


def evaluate(predictions: Sequence[Dict[str, Any]], n_min: int = 20,
             miss_threshold_m: float = 2.0, coverage_radius_m: float = 2.0,
             split: str = "val") -> Dict[str, Any]:
    """对一批 `PredictionBatch.to_dict()` + 对应 GT 做汇总。"""
    n = len(predictions)
    if n == 0:
        return {"available": False, "reason": "没有样本", "n": 0}
    ades, fdes, miss_flags, nlls, covs, pus, pu_labels = [], [], [], [], [], [], []
    fdes_at_min_ade = []
    for row in predictions:
        modes = row.get("modes") or []
        gt = row.get("gt_xy")
        if not modes or gt is None:
            continue
        mm = min_ade_fde(modes, gt)
        ades.append(mm["min_ade"])
        fdes.append(mm["min_fde"])
        fdes_at_min_ade.append(mm["fde_at_min_ade"])
        miss_flags.append(float(mm["min_fde"] > float(miss_threshold_m)))
        nlls.append(mixture_nll(modes, gt))
        covs.append(coverage(modes, gt, coverage_radius_m))
        pu = float(row.get("p_unknown", 0.0))
        pus.append(pu)
        pu_labels.append(miss_flags[-1])
    if not ades:
        return {"available": False, "reason": "没有可评测样本", "n": 0}
    out = {"available": True, "n": len(ades), "split": split,
           "min_ade_m": round(float(np.mean(ades)), 4),
           "fde_at_min_ade_m": round(float(np.mean(fdes_at_min_ade)), 4),
           "min_fde_m": round(float(np.mean(fdes)), 4),
           "miss_rate": round(float(np.mean(miss_flags)), 4),
           "miss_threshold_m": float(miss_threshold_m),
           "mixture_nll": round(float(np.nanmean(nlls)), 4),
           "coverage": round(float(np.mean(covs)), 4),
           "coverage_radius_m": float(coverage_radius_m),
           "p_unknown_mean": round(float(np.mean(pus)), 4),
           "p_unknown_brier": round(float(np.mean((np.asarray(pus) - np.asarray(pu_labels)) ** 2)), 6),
           "note": "指标只对当前 split 有效；n 小则置信有限"}
    if n < int(n_min):
        out["available"] = False
        out["reason"] = "样本只有 %d < %d，指标置信不足，不输出精度结论" % (n, int(n_min))
        out["n"] = n
    return out
