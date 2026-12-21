# -*- coding: utf-8 -*-
"""可规避性场（Avoidability Field）：**从判据导出**的风险场。

与 DRIFT/RiskNet 的本质区别
--------------------------
他们的场是**人为设定的 PDE**：`∂R/∂t = Q − λR + ∇·(D∇R) − ∇·(vR)`，
源项是手调的各向异性高斯（σ_long/σ_lat）、扩散/对流/衰减系数都是超参。

本模块的场**不含任何 PDE 与超参**：

    A(x, τ) = 1 − min_p κ_p(x, τ)

其中 `κ_p` 是"把主车假设放在格点 x、对方处在 t+τ 的位置"时，
"存在可行机动能避免碰撞"的概率质量——也就是 `avoid_solver` 的 κ 在空间/时间上的**重复求值**。
`τ=0` 即单帧场 `A(x)`。

三个直接后果
------------
1. **自洽**：场的等值线 `A(x,τ)=A_c` 恰好是"还能规避/已不可规避"的分界，
   与 zone 判定用的是同一个能力包络与同一套模态后验；论文里不需要两套模型。
2. **无超参**：没有 λ/D/v/σ，只有判据已有的 μ、车辆能力、机动集、模态先验。
3. **可解释**：某个位置为什么红？因为把主车放到那儿，任何机动都躲不开。

余量图（这是"时空"的用处）
--------------------------
    M(x) = max{τ : A(x,τ) < A_c}

"站在这个位置，我还有几秒可以动"。它比单一风险值信息量大得多，
也是 `04 时空风险表征` 右半边时间轴 LRP 的空间对偶。

性能
----
逐格一次 `kappa_pair`（约 20 ms，6 模态 × 紧急可行性 rollout）。
12×12 单帧 ≈ 3 s，这是**离线/异步**的量级：Studio 走后台任务 + 缓存，
前端显示进度而不是把主线程卡住（`/api/avoid/field` 的 `mode=avoidability_time`）。
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


A_CRIT = 0.05          # 前沿阈值（由 executable-LRP 标定，见模块 docstring）
A_HARD = 0.5           # "已进入不可逆冲向碰撞"的水平，仅用于分级着色

ProgressCB = Optional[Callable[[int, int, str], None]]


def _advance(pose: np.ndarray, vel: np.ndarray, dt: float) -> np.ndarray:
    """匀速外推 pose 的平移部分（只用于"反应延迟内对方继续前进"）。"""
    m = np.array(pose, dtype=np.float64, copy=True)
    m[0, 3] += float(vel[0]) * float(dt)
    m[2, 3] += float(vel[2]) * float(dt)
    return m


def _kappa_at(pa: np.ndarray, va: np.ndarray, dims_a: Sequence[float],
              others: List[Dict[str, Any]], params: Dict[str, Any],
              cls_a: str = "vehicle", react_s: float = 0.0,
              evidence: Optional[Dict[str, Any]] = None) -> float:
    """把主车放在 `pa` 处，对**所有**参与者求"全可规避"的概率（min_p κ_p）。

    `react_s`：反应延迟。**双方都前进 τ**（主车在这段时间保持原速、不施加机动），
    之后机动才生效——这等价于"少给了 τ 秒的可用时间"。
    只外推对方而不动主车会破坏相对几何，效果会反（第一版实测偏差反而变大）。

    与相态判定同源：走 `phase_zones.kappa_pair`（= `analyze_pair` 的 κ，只是跳过旧内核）。
    """
    import phase_zones as P
    if react_s and react_s > 0.0:
        pa = _advance(pa, va, react_s)
    k_all = 1.0
    for o in others:
        try:
            po = o["pose"]
            vo = o.get("vel", np.zeros(3))
            if react_s and react_s > 0.0:
                po = _advance(po, vo, react_s)
            k = P.kappa_pair(pa, va, np.zeros(3), list(dims_a),
                             po, vo, np.zeros(3), list(o["dims"]),
                             o.get("cls", "vehicle"), dict(params),
                             evidence=o.get("evidence", evidence))
        except Exception:  # noqa: BLE001
            k = 1.0
        k_all = min(k_all, float(k))
        if k_all <= 1e-6:
            break
    return float(k_all)


# =========================================================================== Stage 4 兼容层
def probabilistic_field(ctx, predictions, params, **kwargs):
    """**新求解器驱动的空间输出**（Stage 4）：风险场 / 可规避度场 / 危险包络。

    与 `field_grid`/`field_time`（旧 A=1−κ 场）的区别：这里逐格调用
    `experiments.solver.action_conditioned_solver.solve`，输出
    `A_q(x)=1−min_{u∈U_q}P_hit(x,u)`、`Ω_q` 与危险包络；旧函数保留为 legacy 对照。

    参数与返回见 `experiments/outputs/spatial.evaluate_spatial`。
    """
    from experiments.outputs import spatial as _spatial
    return _spatial.evaluate_spatial(ctx, predictions, params, **kwargs)


# =========================================================================== 等值线
def contour_segments(field: np.ndarray, grid: Dict[str, Any], level: float
                     ) -> List[List[List[float]]]:
    """Marching squares：把 `field == level` 的等值线取成**世界坐标线段**。

    返回 `[[[x1,z1],[x2,z2]], ...]`（世界 x/z，米）。前端直接连线即可，
    不需要再插值——这样"场的等值线"与判据同源、可逐点复核。
    """
    A = np.asarray(field, dtype=np.float64)
    nz, nx = A.shape
    x0, z0, res = float(grid["x0"]), float(grid["z0"]), float(grid["res"])
    segs: List[List[List[float]]] = []
    if nx < 2 or nz < 2:
        return segs

    for j in range(nz - 1):
        for i in range(nx - 1):
            # 四个采样点（格心）构成的四边形，逆时针
            cs = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            v = [A[c[1], c[0]] for c in cs]
            p = [(x0 + (c[0] + 0.5) * res, z0 + (c[1] + 0.5) * res) for c in cs]
            inside = [vi >= level for vi in v]
            if all(inside) or not any(inside):
                continue
            hits: List[Tuple[float, float]] = []
            for (a, b) in ((0, 1), (1, 2), (2, 3), (3, 0)):
                if inside[a] == inside[b]:
                    continue
                dv = v[b] - v[a]
                t = 0.5 if abs(dv) < 1e-12 else (level - v[a]) / dv
                t = max(0.0, min(1.0, t))
                hits.append((p[a][0] + t * (p[b][0] - p[a][0]),
                             p[a][1] + t * (p[b][1] - p[a][1])))
            if len(hits) == 2:
                segs.append([list(hits[0]), list(hits[1])])
            elif len(hits) == 4:
                # 鞍点：用格心均值决定配对方式
                mean = sum(v) / 4.0
                if mean >= level:
                    segs.append([list(hits[0]), list(hits[1])])
                    segs.append([list(hits[2]), list(hits[3])])
                else:
                    segs.append([list(hits[1]), list(hits[2])])
                    segs.append([list(hits[3]), list(hits[0])])
    return segs


# =========================================================================== 单帧场
def field_grid(center: np.ndarray, va: np.ndarray, dims_a: Sequence[float],
               others: List[Dict[str, Any]], params: Dict[str, Any],
               half_w: float = 15.0, half_h: float = 15.0, res: float = 2.5,
               fast: bool = True, react_s: float = 0.0,
               progress_cb: ProgressCB = None,
               evidence: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """在中心车周围生成 `A(x)=1−κ(x)` 栅格（τ=0 的空间切片）。

    坐标系与 `avoid_field` 一致（世界 x/z）；返回 `{grid, field, kappa}`，
    `field` 是**绝对**不可规避程度（0..1），不是灰度、不是按帧归一化。
    """
    t_start = time.time()
    cx, cz = float(center[0, 3]), float(center[2, 3])
    nx = int(max(3, round(2 * half_w / res)))
    nz = int(max(3, round(2 * half_h / res)))
    if fast and len(others) > 8:
        d = [float(np.linalg.norm(np.asarray(o["pose"], float)[:3, 3]
                                  - np.array([cx, center[1, 3], cz]))) for o in others]
        order = np.argsort(d)[:8]
        others = [others[i] for i in order]
    A = np.zeros((nz, nx), dtype=np.float64)
    K = np.ones((nz, nx), dtype=np.float64)
    total = nz * nx
    done = 0
    for j in range(nz):
        z = cz - half_h + (j + 0.5) * res
        for i in range(nx):
            x = cx - half_w + (i + 0.5) * res
            pa = np.array(center, dtype=np.float64).copy()
            pa[0, 3], pa[2, 3] = x, z
            k = _kappa_at(pa, va, dims_a, others, params, react_s=react_s, evidence=evidence)
            K[j, i] = k
            A[j, i] = 1.0 - k
            done += 1
        if progress_cb is not None:
            progress_cb(done, total, "τ=0")
    return {"grid": {"x0": cx - half_w, "z0": cz - half_h, "res": float(res),
                     "nx": nx, "nz": nz},
            "field": A, "kappa": K,
            "ms": round((time.time() - t_start) * 1e3, 1)}


def scalar_ahead(center: np.ndarray, va: np.ndarray, dims_a: Sequence[float],
                 others: List[Dict[str, Any]], params: Dict[str, Any],
                 corridor_m: float = 40.0, n: int = 8, fast: bool = True,
                 react_s: float = 0.0) -> float:
    """沿主车前方取 n 个采样点，返回**最大** `A`（= 前方走廊最不可规避处）。

    这是给 LCRD 用的标量：一条车道越"不可规避"，值越大。
    """
    if react_s and react_s > 0.0:
        others = [dict(o, pose=_advance(o["pose"], o.get("vel", np.zeros(3)), float(react_s)))
                  for o in others]
    cx, cz = float(center[0, 3]), float(center[2, 3])
    sp = float(np.linalg.norm(va))
    fwd = (np.asarray(va, dtype=np.float64) / sp) if sp > 0.5 else np.array(
        [center[0, 2], 0.0, center[2, 2]])
    fwd[1] = 0.0
    nf = float(np.linalg.norm(fwd))
    fwd = fwd / nf if nf > 1e-9 else np.array([0.0, 0.0, 1.0])
    best = 0.0
    for k in range(1, int(n) + 1):
        s = corridor_m * k / float(n)
        pa = np.array(center, dtype=np.float64).copy()
        pa[0, 3] = cx + s * fwd[0]
        pa[2, 3] = cz + s * fwd[2]
        kk = _kappa_at(pa, va, dims_a, others, params, react_s=react_s)
        best = max(best, 1.0 - kk)
        if best >= 1.0 - 1e-9:
            break
    return float(best)


# =========================================================================== 时空场
def field_time(center: np.ndarray, va: np.ndarray, dims_a: Sequence[float],
               others_at, params: Dict[str, Any],
               taus: Sequence[float] = (0.0, 1.0, 2.0),
               half_w: float = 15.0, half_h: float = 15.0, res: float = 2.5,
               fast: bool = True, acrit: float = A_CRIT,
               progress_cb: ProgressCB = None,
               evidence_at=None) -> Dict[str, Any]:
    """**时空可规避性场** `A(x, τ)`：在格点 x、未来 τ 秒时的不可规避程度。

    与单帧场的区别（这是对"结构太简单"的回答）：
      1. **时间维**：`others_at(τ)` 给出各参与者在 t+τ 的真实/预测状态
         （离线用数据集真值，在线接预测器），而不是假设他们停在原地；
      2. **余量图** `margin(x) = max{τ : A(x,τ) < A_crit}`：
         "站在这个位置，我还有几秒可以动"——比单一风险值信息量大得多；
      3. **等值线**：每个 τ 的 `A=A_crit` 前沿按世界坐标返回，前端直接画；
      4. τ=0 时退化为原来的场，保证向后兼容。

    `evidence_at(τ)` 可选：给该时刻的行为证据（行为证据→模态后验，02 那一支）。
    返回 `{grid, taus, A:(n_tau,nz,nx), margin:(nz,nx), kappa, contours, ms}`。
    """
    t_start = time.time()
    cx, cz = float(center[0, 3]), float(center[2, 3])
    nx = int(max(3, round(2 * half_w / res)))
    nz = int(max(3, round(2 * half_h / res)))
    ts = [float(t) for t in taus]
    A = np.zeros((len(ts), nz, nx), dtype=np.float64)
    K = np.ones((len(ts), nz, nx), dtype=np.float64)
    grid = {"x0": cx - half_w, "z0": cz - half_h, "res": float(res), "nx": nx, "nz": nz}
    contours: List[List[List[List[float]]]] = []
    total = max(1, len(ts) * nz * nx)
    done = 0
    for ti, tau in enumerate(ts):
        others = list(others_at(tau))
        if fast and len(others) > 8:
            d = [float(np.linalg.norm(np.asarray(o["pose"], float)[:3, 3]
                                      - np.array([cx, center[1, 3], cz]))) for o in others]
            order = np.argsort(d)[:8]
            others = [others[i] for i in order]
        ev = evidence_at(tau) if callable(evidence_at) else None
        for j in range(nz):
            z = cz - half_h + (j + 0.5) * res
            for i in range(nx):
                x = cx - half_w + (i + 0.5) * res
                pa = np.array(center, dtype=np.float64).copy()
                pa[0, 3], pa[2, 3] = x, z
                k = _kappa_at(pa, va, dims_a, others, params, evidence=ev)
                K[ti, j, i] = k
                A[ti, j, i] = 1.0 - k
                done += 1
        contours.append(contour_segments(A[ti], grid, float(acrit)))
        if progress_cb is not None:
            progress_cb(done, total, "τ=%.2fs" % tau)
    # 余量图：最大的 τ 使 A(τ) < A_crit；都不满足则为 0
    margin = np.zeros((nz, nx), dtype=np.float64)
    for j in range(nz):
        for i in range(nx):
            ok = [ts[t] for t in range(len(ts)) if A[t, j, i] < acrit]
            margin[j, i] = max(ok) if ok else 0.0
    return {"grid": grid, "taus": ts, "A": A, "kappa": K, "margin": margin,
            "contours": contours, "acrit": float(acrit),
            "ms": round((time.time() - t_start) * 1e3, 1)}


# =========================================================================== 05 LRP 曲面
def path_slice(ft: Dict[str, Any], pose: np.ndarray, vel: Sequence[float],
               acrit: Optional[float] = None, window_m: float = 60.0) -> Dict[str, Any]:
    """把时空场沿主车**直行**路径切片：返回 A(路径, τ) 与穿越前沿的时间 τ*。

    `S_LRP = {(x,τ): A(x,τ)=A_crit}` 是等值面；沿主车路径切片即得"LRP 曲线"：
        τ*(t) = max{τ : A(ego(t)+v·τ, τ) < A_crit}
    物理含义：**若保持当前速度直行，还能安全推进多少秒**。τ* 归零的那一帧就是
    路径上的 LRP，与 `05 Executable-LRP` 互为交叉验证。

    `ft` 是 `field_time` 的返回；路径点用双线性在对应 τ 的栅格上采样。
    """
    from typing import Any as _Any  # noqa: F401
    ac = float(ft.get("acrit", A_CRIT) if acrit is None else acrit)
    g = ft["grid"]
    ts = [float(t) for t in ft["taus"]]
    p0 = np.asarray(pose, dtype=np.float64)
    v = np.asarray(vel, dtype=np.float64).ravel()
    vx, vz = float(v[0]), float(v[-1]) if v.size >= 3 else float(v[1])
    samples: List[Dict[str, Any]] = []
    tau_star = 0.0
    crossed = False
    for ti, tau in enumerate(ts):
        wx = float(p0[0, 3]) + vx * tau
        wz = float(p0[2, 3]) + vz * tau
        A = _bilinear(ft["A"][ti], g, wx, wz)
        samples.append({"tau": tau, "pos": [round(wx, 3), round(wz, 3)],
                        "A": round(float(A), 6)})
        if A < ac:
            tau_star = tau
        else:
            crossed = True
            break
    return {"acrit": ac, "samples": samples, "tau_star": float(tau_star),
            "frontier_crossed": bool(crossed), "n_tau": len(ts)}


def _bilinear(arr: np.ndarray, grid: Dict[str, Any], wx: float, wz: float) -> float:
    """在栅格（格心采样）上做双线性插值；越界取最近格。"""
    A = np.asarray(arr, dtype=np.float64)
    nz, nx = A.shape
    fx = (float(wx) - float(grid["x0"])) / float(grid["res"]) - 0.5
    fz = (float(wz) - float(grid["z0"])) / float(grid["res"]) - 0.5
    i0 = max(0, min(nx - 1, int(np.floor(fx))))
    j0 = max(0, min(nz - 1, int(np.floor(fz))))
    i1 = min(nx - 1, i0 + 1)
    j1 = min(nz - 1, j0 + 1)
    tx = max(0.0, min(1.0, fx - i0))
    tz = max(0.0, min(1.0, fz - j0))
    return float((A[j0, i0] * (1 - tx) + A[j0, i1] * tx) * (1 - tz)
                 + (A[j1, i0] * (1 - tx) + A[j1, i1] * tx) * tz)
