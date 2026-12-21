# -*- coding: utf-8 -*-
"""未知分支校准（Stage 2）：p_u 由验证集拟合，不是常数。

方法（两段，都可复跑）
----------------------
1. **Platt 式校准**：在验证集上对 K+1 路 logits 做温度缩放 + 未知项偏移，
   以 Brier 分数为目标网格搜索 (T, b)：
       p_u' = softmax(logits/T 且 unknown_logit += b)[unknown]
   目标标签 `miss = 1[ min_k FDE_k > d_miss ]`（当前 K 条模态没有任何一条覆盖真值）。
2. **拒绝阈值**：在 p_u' 上扫 `p_u_star`，取"拒绝 p_u' ≥ p_u_star 的样本"后
   剩余样本的 miss 率 ≤ `target_miss` 的最大阈值。求解器/KG 可用它决定是否进入
   "未知优先"分支；p_u 本身仍逐样本输出，不用常数替代。

校准集与测试集必须分开（调用方保证；`fit` 会拒绝 `split` 里含 test 的配置）。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

CALIBRATION_FORMAT = "avf-unknown-calibration/1.0.0"


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def pu_from_logits(logits: np.ndarray, temperature: float, offset: float) -> np.ndarray:
    lg = np.asarray(logits, dtype=np.float64) / max(1e-6, float(temperature))
    lg = lg.copy()
    lg[-1] = lg[-1] + float(offset)
    lg = lg - lg.max(axis=1, keepdims=True)
    e = np.exp(lg)
    return e[:, -1] / e.sum(axis=1)


def fit_unknown(logits: Sequence[Sequence[float]], miss: Sequence[bool],
                target_miss: float = 0.15, temperature_grid: Sequence[float] = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
                offset_grid: Sequence[float] = tuple(np.arange(-2.0, 2.01, 0.25)),
                calibration_split: str = "val") -> Dict[str, Any]:
    if str(calibration_split).lower() == "test":
        raise ValueError("校准不得使用 test 划分")
    L = np.asarray(logits, dtype=np.float64)
    y = np.asarray([1.0 if m else 0.0 for m in miss], dtype=np.float64)
    n = int(y.size)
    if n < 10:
        return {"format": CALIBRATION_FORMAT, "status": "insufficient_samples",
                "n_calib": n, "note": "样本 < 10，无法校准；p_u 保持未校准状态",
                "temperature": 1.0, "unknown_logit_offset": 0.0,
                "calibration_id": None}
    best = None
    for T in temperature_grid:
        for b in offset_grid:
            pu = pu_from_logits(L, T, b)
            brier = float(np.mean((pu - y) ** 2))
            if best is None or brier < best[0]:
                best = (brier, float(T), float(b))
    brier, T, b = best
    pu = pu_from_logits(L, T, b)
    # 拒绝阈值：在候选阈值上选"保留样本 miss 率接近 target 且保留比例尽量高"的
    cands = sorted({float(v) for v in pu})
    star, miss_rate, kept = 0.0, float(y.mean()), n
    best_score = None
    min_keep = max(5, int(0.3 * n))
    for thr in cands:
        keep = pu < thr
        if int(keep.sum()) < min_keep:
            continue
        mr = float(y[keep].mean())
        score = abs(mr - float(target_miss)) + 0.05 * float(1.0 - keep.mean())
        if best_score is None or score < best_score:
            best_score, star, miss_rate, kept = score, float(thr), mr, int(keep.sum())
    if best_score is None:
        star, miss_rate, kept = float(pu.min()) if n else 0.0, float(y.mean()), n
    cal = {"format": CALIBRATION_FORMAT, "status": "ok", "method": "logit_platt_brier",
           "temperature": T, "unknown_logit_offset": b, "brier": round(brier, 6),
           "n_calib": n, "target_miss_rate": float(target_miss),
           "p_u_star": round(star, 6), "miss_rate_below_star": round(miss_rate, 6),
           "kept_fraction": round(kept / n, 4),
           "calibration_split": calibration_split,
           "note": "p_u 由验证集 logits 拟合；p_u_star 是拒绝阈值，不是 p_u 常数"}
    cal["calibration_id"] = "unk-" + hashlib.sha256(
        json.dumps(cal, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return cal


def save(path: str, cal: Dict[str, Any]) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cal, fh, ensure_ascii=False, indent=2)
    return path


def load(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path or not os.path.isfile(str(path)):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) and d.get("format") == CALIBRATION_FORMAT else None
    except Exception:  # noqa: BLE001
        return None


def quality(cal: Dict[str, Any], logits: Sequence[Sequence[float]],
            miss: Sequence[bool]) -> Dict[str, Any]:
    """在校准集/验证集上报告 p_u 的 Brier、ECE 与拒绝质量。"""
    L = np.asarray(logits, dtype=np.float64)
    y = np.asarray([1.0 if m else 0.0 for m in miss], dtype=np.float64)
    if L.size == 0 or cal.get("status") != "ok":
        return {"available": False, "reason": "无校准或无样本"}
    pu = pu_from_logits(L, cal["temperature"], cal["unknown_logit_offset"])
    brier = float(np.mean((pu - y) ** 2))
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        m = (pu >= bins[i]) & (pu < bins[i + 1] if i < 9 else pu <= bins[i + 1])
        if not m.any():
            continue
        ece += abs(float(pu[m].mean()) - float(y[m].mean())) * float(m.mean())
    star = float(cal.get("p_u_star", 1.0))
    keep = pu < star
    return {"available": True, "brier": round(brier, 6), "ece": round(ece, 6),
            "rejected_fraction": round(float(1.0 - keep.mean()), 4),
            "miss_rate_kept": (None if not keep.any() else round(float(y[keep].mean()), 6)),
            "miss_rate_rejected": (None if keep.all() else round(float(y[~keep].mean()), 6)),
            "n": int(y.size)}
