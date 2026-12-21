# -*- coding: utf-8 -*-
"""M4：可规避性场的自适应（四叉树）求解。

先说清楚它**不是**什么
----------------------
`docs/method_v2.md` 原计划用 Lipschitz 界做可证剪枝。但 $A(x)=1-\min_p\kappa_p(x)$
是**模态质量的阶梯函数**——在某条机动可行域的边界上会从 1 直接跳到 0，
不存在有意义的全局 Lipschitz 常数。硬套一个 `L` 会得到"看起来有界、实际漏掉前沿"的结果。

所以这里实现的是**自适应细分 + 同侧一致性剪枝**：
  * 一个格子采样"格心 + 四角"共 5 点；
  * 5 点都在 $A_c$ 同一侧 → 接受为整格（safe / risk）；
  * 否则四分，直到 `res_min` 或 `max_depth`。
剪掉的是**没检测到前沿穿越**的格子；误差不宣称有界，而是用与暴力栅格的
实测 IoU 报告（`tools/eval_quadtree_field.py`）。这在论文里必须写成"经验一致"。

收益
----
远离威胁的大片同侧区域一次判完（16 格只要 5 次求值），只在 $A=A_c$ 附近细分。
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ProgressCB = Optional[Callable[[int, int, str], None]]


def _a_at(px: float, pz: float, center, va, dims_a, others, params,
          evidence) -> float:
    try:
        import avoidability_field as _self
    except ImportError:  # 作为包导入时
        from . import avoidability_field as _self  # type: ignore
    pa = np.array(center, dtype=np.float64).copy()
    pa[0, 3], pa[2, 3] = float(px), float(pz)
    k = _self._kappa_at(pa, va, dims_a, others, params, evidence=evidence)
    return 1.0 - float(k)


def quadtree_field(center: np.ndarray, va: np.ndarray, dims_a: Sequence[float],
                   others: List[Dict[str, Any]], params: Dict[str, Any],
                   half_w: float = 15.0, half_h: float = 15.0, res: float = 2.5,
                   acrit: float = 0.05, max_depth: int = 6,
                   fast: bool = True, evidence: Optional[Dict[str, Any]] = None,
                   progress_cb: ProgressCB = None) -> Dict[str, Any]:
    """自适应求解 `A(x)`，返回与 `field_grid` 同形的栅格 + 叶子/求值统计。"""
    import avoidability_field as _self  # noqa: E402
    t0 = time.time()
    cx, cz = float(center[0, 3]), float(center[2, 3])
    if fast and len(others) > 8:
        d = [float(np.linalg.norm(np.asarray(o["pose"], float)[:3, 3]
                                  - np.array([cx, center[1, 3], cz]))) for o in others]
        order = np.argsort(d)[:8]
        others = [others[i] for i in order]
    nx = int(max(3, round(2 * half_w / res)))
    nz = int(max(3, round(2 * half_h / res)))

    leaves: List[Tuple[float, float, float, float]] = []   # (cx, cz, half, value)
    n_eval = 0
    res_min = float(res)

    def _eval(px: float, pz: float) -> float:
        nonlocal n_eval
        n_eval += 1
        return _a_at(px, pz, center, va, dims_a, others, params, evidence)

    def _visit(mx: float, mz: float, h: float, depth: int) -> None:
        px = [mx, mx - h * 0.98, mx + h * 0.98, mx - h * 0.98, mx + h * 0.98]
        pz = [mz, mz - h * 0.98, mz - h * 0.98, mz + h * 0.98, mz + h * 0.98]
        vals = [_eval(x, z) for x, z in zip(px, pz)]
        lo, hi = min(vals), max(vals)
        if hi < acrit:
            leaves.append((mx, mz, h, 0.0))
            return
        if lo >= acrit:
            leaves.append((mx, mz, h, min(1.0, float(np.mean(vals)))))
            return
        if (h * 0.5 <= res_min) or depth >= max_depth:
            leaves.append((mx, mz, h, float(vals[0])))
            return
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                _visit(mx + sx * h * 0.5, mz + sz * h * 0.5, h * 0.5, depth + 1)

    # 根：覆盖整个窗口的一个方形树（长宽不同时取较大的一半）
    h_root = max(half_w, half_h)
    _visit(cx, cz, h_root, 0)

    # 光栅化：格心落在哪个叶子里就取哪个叶子的值（大叶先填、小叶后覆盖）
    field = np.zeros((nz, nx), dtype=np.float64)
    covered = np.zeros((nz, nx), dtype=bool)
    for mx, mz, h, v in sorted(leaves, key=lambda t: -t[2]):
        i0 = max(0, int(np.floor((mx - h - (cx - half_w)) / res)))
        i1 = min(nx - 1, int(np.floor((mx + h - (cx - half_w)) / res)))
        j0 = max(0, int(np.floor((mz - h - (cz - half_h)) / res)))
        j1 = min(nz - 1, int(np.floor((mz + h - (cz - half_h)) / res)))
        for j in range(j0, j1 + 1):
            zc = cz - half_h + (j + 0.5) * res
            for i in range(i0, i1 + 1):
                xc = cx - half_w + (i + 0.5) * res
                if abs(xc - mx) <= h and abs(zc - mz) <= h:
                    field[j, i] = v
                    covered[j, i] = True
    if progress_cb is not None:
        progress_cb(n_eval, n_eval, "quadtree")
    return {"grid": {"x0": cx - half_w, "z0": cz - half_h, "res": float(res),
                     "nx": nx, "nz": nz},
            "field": field, "covered": covered,
            "leaves": len(leaves), "n_eval": int(n_eval),
            "max_depth": int(max_depth), "solver": "quadtree",
            "ms": round((time.time() - t0) * 1e3, 1)}
