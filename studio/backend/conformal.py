# -*- coding: utf-8 -*-
"""共形校准（M3）：把"残余风险 ε"从手设的 0.05 换成有覆盖保证的分位数。

为什么需要它
------------
判据 `_analyze_pair_v2` 用 ε 把 p_hit0 / p_c / κ 切成四相态：

    safe    : p_hit0 ≤ ε
    warning : p_c    ≥ 1 − ε
    danger  : κ      ≥ 1 − ε
    occurrence: 否则

ε=0.05 是手设的，没有统计含义。split conformal 给出：

    ε̂ = Quantile_{⌈(n+1)(1−α)⌉/n}( {p_hit0} on 标定集的安全帧 )

对可交换数据有 `Pr(p_hit0 > ε̂) ≤ α`，即**误警率的统计上界**。
同一套分位数分别用于 p_c 与 κ（`1 − ε_c`、`1 − ε_κ`），得到三档门槛。

三条实现纪律
------------
1. **有限样本修正**：分位点取 `⌈(n+1)(1−α)⌉/n`（不是 lib 默认的 `1−α`），
   否则 n 小时上界不成立；`method="higher"` 保证取到实测样本值。
2. **标定/验证分离**：一半算门槛、一半量经验覆盖，避免自证。
3. **退化安全**：样本 < 20 或 α·(n+1) < 1 时返回 `None`，调用方回退手设 ε（不假装有保证）。
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

MIN_SAMPLES = 20


def conformal_quantile(scores: Sequence[float], alpha: float = 0.05) -> Optional[float]:
    """split-conformal 的有限样本分位数；样本不足返回 None。"""
    s = np.asarray([float(x) for x in scores if x is not None], dtype=np.float64)
    n = int(s.size)
    if n < MIN_SAMPLES or not (0.0 < float(alpha) < 1.0):
        return None
    k = int(math.ceil((n + 1) * (1.0 - float(alpha))))
    k = min(n, max(1, k))
    # k/n 分位（higher）：第 k 小的值
    return float(np.sort(s)[k - 1])


def calibrate(p_hit0_safe: Sequence[float], one_minus_pc_safe: Sequence[float],
              one_minus_kappa_safe: Sequence[float], alpha: float = 0.05,
              meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """在一批**真值安全**的帧上算三档门槛。"""
    e0 = conformal_quantile(p_hit0_safe, alpha)
    ec = conformal_quantile(one_minus_pc_safe, alpha)
    ek = conformal_quantile(one_minus_kappa_safe, alpha)
    out = {
        "alpha": float(alpha),
        "n_calib": int(len(list(p_hit0_safe))),
        "eps_p_hit0": e0,
        "eps_p_c": ec,
        "eps_kappa": ek,
        "fallback_eps": 0.05,
        "method": "split-conformal, finite-sample corrected, method=higher",
    }
    out.update(meta or {})
    return out


def empirical_coverage(scores: Sequence[float], eps: Optional[float]) -> Optional[float]:
    """`Pr(score ≤ ε)` 的经验值（验证集上用）。"""
    s = np.asarray([float(x) for x in scores if x is not None], dtype=np.float64)
    if s.size == 0 or eps is None:
        return None
    return float(np.mean(s <= float(eps) + 1e-12))


def save(path: str, cal: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cal, fh, ensure_ascii=False, indent=2)


def load(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) and "eps_p_hit0" in d else None
    except Exception:  # noqa: BLE001
        return None
