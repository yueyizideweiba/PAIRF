# -*- coding: utf-8 -*-
"""解析接触概率（Stage 3 的估计量替换）。

动机
----
原实现把 `h_k(u)` 估成"模态内样本的碰撞比例"：从模态均值上加 Gauss-Markov 噪声采
S 条样本，逐条做 OBB-SAT，数命中比例。该估计量有三个结构性缺陷：

1. **分辨率**：最小非零增量是 `p_k/S`。S=4、K=6 时约 0.04，而 KG 会把机会约束阈值
   ε 收紧到 0.01 —— `P_hit ≤ ε` 在统计上**不可判定**，相态结构性落 danger/occurrence。
2. **方差**：同一窗口换随机种子，p_hit0 实测波动达 ±0.29，相态在 danger/occurrence
   间横跳。保守可证性分级因此失去判别力。
3. **成本**：|U| × J × K × S 次 rollout 接触检测。

本模块用**解析高斯积分**替代计数：模态在每个时刻是高斯 `N(μ_t, Σ_t)`，
碰撞事件 = 对方中心落入两个 OBB 的 Minkowski 和。把该区域在自车体坐标系下用
轴对齐矩形保守近似。

纵/横向联合概率（而非独立乘积）
--------------------------------
矩形区域概率曾直接写成两个一维高斯区间概率之积 `P_long·P_lat`，这只在旋转到
自车体系后纵向分量与横向分量**不相关**时成立。协方差若来自世界系下的一个
各向异性但轴对齐的误差（例如 QTP 的分位数宽度在"预测时刻的自车朝向"下对角），
一旦自车在候选动作 `u` 下发生转向，rollout 航向 `yaw_e[i]` 会偏离预测时刻的
朝向，自车体系的纵/横轴不再是协方差的主轴，残留的协方差交叉项 `Cov(long,lat)`
就不再是零——恰恰是转向/变道这类最需要可规避性判据的动作。

本模块改用**条件高斯**精确处理这个相关性：把联合矩形概率写成

    P(X∈I_long, Y∈I_lat) = ∫_{I_long} f_X(x)·[Φ(·)−Φ(·)] dx

（`X` 纵向、`Y` 横向，内层是给定 `X=x` 时 `Y|X` 的条件正态 CDF 之差），用
Gauss-Legendre 数值积分计算。当残留相关系数 `ρ=0`（各向同性 `sigma_m` 或轴对
齐协方差，是旧版两个 OBB 的 Minkowski 和的全部用例）时，该积分精确退化为
原来的乘积形式，不改变任何既有结果；只有 `ρ≠0` 时才会分叉到数值积分路径。

时域并集
--------
各时刻位置强相关，朴素的 `1-Π(1-P_t)` 会严重高估。采样器用一阶 Gauss-Markov（ρ），
相关时间 `τ = -dt/ln ρ`。按 τ 把时域切成**相关块**：块内扰动近似完全相关，
块概率取 `max_t P_t`；块间近似独立，再做独立并集：

    P_union = 1 - Π_blocks (1 - max_{t∈block} P_t)

这保证了 `max_t P_t ≤ P_union ≤ 1-Π_t(1-P_t)` —— 即不低于任一单步概率（这是
概率并集的硬下界），也不超过完全独立时的上界。早期用过 `1-Π(1-P_t)^(dt/τ)`
的"等效独立次数"折算，但它会跌破 `max_t P_t`（实测正面接近场景给出 0.49，
而真值 0.92），对安全方法是危险的低估，已废弃。

自车在固定动作 u 下是确定性的（这是"动作条件"求解的前提），故只对他车积分。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ANALYTIC_CONTACT_VERSION = "analytic-contact/1.2.0"

_SQRT2 = math.sqrt(2.0)


def _phi(x: np.ndarray) -> np.ndarray:
    """标准正态 CDF（向量化，用 erf，不依赖 scipy）。"""
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / _SQRT2))


def _interval_prob(half: np.ndarray, mean: np.ndarray,
                   sigma: np.ndarray) -> np.ndarray:
    """P(|X - mean| ≤ half)，X~N(mean_actual, sigma²)；这里 mean 是相对均值偏移。"""
    s = np.maximum(sigma, 1e-6)
    return _phi((half - mean) / s) - _phi((-half - mean) / s)


_GL_N = 48
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_GL_N)  # 节点/权重，定义域 [-1,1]


def _joint_rect_prob(h_long: np.ndarray, h_lat: np.ndarray, d_long: np.ndarray,
                     d_lat: np.ndarray, sig_long: np.ndarray, sig_lat: np.ndarray,
                     rho: np.ndarray) -> np.ndarray:
    """P(X∈[-h_long,h_long], Y∈[-h_lat,h_lat])，(X,Y) 为相关二维高斯。

    X~N(d_long,sig_long²)，Y~N(d_lat,sig_lat²)，相关系数 `rho`（旋转到自车系后
    残留的协方差交叉项）。`rho≈0` 的逐步条目直接走闭式乘积（与旧实现逐位一致，
    不引入数值积分误差）；其余条目用条件高斯 + Gauss-Legendre 数值积分：

        P = ∫ φ(u)·[Φ((h_lat−μ_{Y|X})/σ_{Y|X}) − Φ((−h_lat−μ_{Y|X})/σ_{Y|X})] du

    u 为标准化的 X（在 [a,b] 上），μ_{Y|X}=d_lat+ρ·σ_lat·u，σ_{Y|X}=σ_lat·√(1−ρ²)。
    ρ=0 时 μ_{Y|X}、σ_{Y|X} 与 u 无关，积分精确退化为 `p_long·p_lat`。
    """
    sig_long = np.maximum(np.asarray(sig_long, dtype=np.float64), 1e-6)
    sig_lat = np.maximum(np.asarray(sig_lat, dtype=np.float64), 1e-6)
    rho = np.clip(np.asarray(rho, dtype=np.float64), -0.999, 0.999)
    d_long = np.asarray(d_long, dtype=np.float64)
    d_lat = np.asarray(d_lat, dtype=np.float64)
    h_long = np.asarray(h_long, dtype=np.float64)
    h_lat = np.asarray(h_lat, dtype=np.float64)

    a = (-h_long - d_long) / sig_long
    b = (h_long - d_long) / sig_long
    p_long = _phi(b) - _phi(a)
    p_lat = _interval_prob(h_lat, d_lat, sig_lat)

    out = p_long * p_lat
    idx = np.where(np.abs(rho) > 1e-9)[0]
    if idx.size:
        # Wide standardized limits (e.g. ±400 σ) make a fixed-order rule
        # skip the central mass altogether. Omitted normal tails total < 3e-19.
        ai = np.clip(a[idx], -9., 9.)[:, None]
        bi = np.clip(b[idx], -9., 9.)[:, None]
        u = ai + (bi - ai) * (_GL_X[None, :] + 1.0) / 2.0          # [m, Nq]
        w = (bi - ai) / 2.0 * _GL_W[None, :]                        # [m, Nq]
        phi_u = np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
        r = rho[idx][:, None]
        sl = sig_lat[idx][:, None]
        cond_sig = sl * np.sqrt(np.maximum(1e-9, 1.0 - r * r))
        cond_mu = d_lat[idx][:, None] + r * sl * u
        hlt = h_lat[idx][:, None]
        inner = (_phi((hlt - cond_mu) / cond_sig)
                 - _phi((-hlt - cond_mu) / cond_sig))
        out[idx] = np.clip(np.sum(w * phi_u * inner, axis=1), 0.0, 1.0)
    return np.clip(out, 0.0, 1.0)


def correlation_time(rho: float, dt: float) -> float:
    """一阶 Gauss-Markov 的相关时间 τ = -dt / ln ρ。"""
    rho = float(min(max(rho, 1e-6), 1.0 - 1e-9))
    return float(-float(dt) / math.log(rho))


def minkowski_half_extents(dims_ego: Sequence[float], dims_other: Sequence[float],
                           d_yaw: float) -> Tuple[float, float]:
    """两 OBB 的 Minkowski 和在自车体系下的轴对齐外接半长（纵向, 横向）。

    dims 约定 (width, height, length)。d_yaw = yaw_other - yaw_ego。
    对方 OBB 在自车轴上的支撑长度 = |l/2·cosΔ| + |w/2·sinΔ|（纵向），横向对偶。
    """
    w_e, l_e = float(dims_ego[0]), float(dims_ego[2])
    w_o, l_o = float(dims_other[0]), float(dims_other[2])
    c, s = abs(math.cos(d_yaw)), abs(math.sin(d_yaw))
    half_long = 0.5 * l_e + (0.5 * l_o * c + 0.5 * w_o * s)
    half_lat = 0.5 * w_e + (0.5 * l_o * s + 0.5 * w_o * c)
    return float(half_long), float(half_lat)


def _yaw_series(xy: np.ndarray, fallback: float) -> np.ndarray:
    """由均值轨迹差分得到逐步航向；静止段沿用上一个有效航向。"""
    n = xy.shape[0]
    out = np.full(n, float(fallback), dtype=np.float64)
    last = float(fallback)
    for i in range(n):
        j = max(0, i - 1)
        dx, dz = xy[i, 0] - xy[j, 0], xy[i, 1] - xy[j, 1]
        if i > 0 and (dx * dx + dz * dz) > 1e-12:
            last = math.atan2(dx, dz)
        out[i] = last
    return out


def mode_contact_probability(
        ego_poses: Sequence[np.ndarray], dims_ego: Sequence[float],
        mode_xy: Sequence[Sequence[float]], dims_other: Sequence[float],
        dt: float, sigma_m: float = 0.3,
        cov_profile: Optional[Sequence[Sequence[float]]] = None,
        rho: float = 0.8, sigma_growth: str = "const",
        other_yaw0: float = 0.0, block_div: float = 2.0) -> Dict[str, Any]:
    """单个模态在固定自车动作下的接触近似分值。

    参数
    ----
    ego_poses    : rollout 输出的逐步 4×4 位姿
    mode_xy      : 模态均值轨迹 [T,2]，世界系 (x, z)
    sigma_m      : 各向同性标准差（无协方差头时）
    cov_profile  : 逐步世界系协方差 [(xx, xz, zz), ...]，有则优先
    rho          : 采样器的 Gauss-Markov 相关系数，用于时域并集折算
    sigma_growth : "const" 与现有采样器一致；"sqrt" 让 σ 随 √t 增长（更物理）
    block_div    : 相关块长 = τ/block_div。默认 2.0 —— 在 220 个随机场景上对标
                   4000 样本 MC 标定：τ/1 与 τ/2 的 MAE 相同（0.027），但 τ/2 的
                   系统偏差为 +0.007（保守侧）而 τ/1 为 −0.005（冒进侧），且
                   "低估超过 0.1"的场景数由 12 降到 7。

    返回 {"p": 并集概率, "p_by_step": [...], "first_contact_s": 期望首次接触时刻}
    """
    poses = list(ego_poses)
    xy = np.asarray(mode_xy, dtype=np.float64)
    n = int(min(len(poses), xy.shape[0]))
    if n <= 0:
        return {"p": 0.0, "p_by_step": [], "first_contact_s": None,
                "version": ANALYTIC_CONTACT_VERSION}
    xy = xy[:n]
    yaw_o = _yaw_series(xy, other_yaw0)

    ego_xz = np.empty((n, 2), dtype=np.float64)
    yaw_e = np.empty(n, dtype=np.float64)
    for i in range(n):
        m = np.asarray(poses[i], dtype=np.float64)
        ego_xz[i, 0] = m[0, 3]
        ego_xz[i, 1] = m[2, 3]
        yaw_e[i] = math.atan2(m[0, 2], m[2, 2])

    # 相对均值 → 自车体系（纵向 fwd=(sin,cos)，横向 left=(cos,-sin)）
    d = xy - ego_xz
    fwd = np.stack([np.sin(yaw_e), np.cos(yaw_e)], axis=1)
    left = np.stack([np.cos(yaw_e), -np.sin(yaw_e)], axis=1)
    d_long = np.einsum("ij,ij->i", d, fwd)
    d_lat = np.einsum("ij,ij->i", d, left)

    # 协方差 → 自车体系的边缘标准差 + 残留相关系数
    rho_lt = np.zeros(n)
    if cov_profile is not None and len(cov_profile) >= n:
        sig_long = np.empty(n)
        sig_lat = np.empty(n)
        for i in range(n):
            xx, xz, zz = (float(cov_profile[i][0]), float(cov_profile[i][1]),
                          float(cov_profile[i][2]))
            cov = np.array([[xx, xz], [xz, zz]], dtype=np.float64)
            sig_long[i] = math.sqrt(max(1e-8, fwd[i] @ cov @ fwd[i]))
            sig_lat[i] = math.sqrt(max(1e-8, left[i] @ cov @ left[i]))
            cross = float(fwd[i] @ cov @ left[i])
            rho_lt[i] = cross / max(1e-9, sig_long[i] * sig_lat[i])
    else:
        base = max(1e-3, float(sigma_m))
        if sigma_growth == "sqrt":
            g = np.sqrt(np.arange(1, n + 1) * float(dt) / max(1e-6, float(dt)))
            g = g / g[0]
            sig_long = base * g
        else:
            sig_long = np.full(n, base)
        sig_lat = sig_long.copy()
        # 各向同性（标量 σ）时 fwd⊥left ⇒ 交叉项恒为 0，rho_lt 保持全零

    half_long = np.empty(n)
    half_lat = np.empty(n)
    for i in range(n):
        hl, hw = minkowski_half_extents(dims_ego, dims_other,
                                        float(yaw_o[i] - yaw_e[i]))
        half_long[i], half_lat[i] = hl, hw

    # 纵/横向联合矩形概率（见模块说明）：rho_lt=0 的步精确退化为旧的乘积实现
    p_step = _joint_rect_prob(half_long, half_lat, d_long, d_lat,
                              sig_long, sig_lat, rho_lt)

    tau = correlation_time(rho, dt)
    # 相关块：块内完全相关取 max，块间独立做并集。保证 P_union ≥ max_t P_t。
    block = max(1, int(round(tau / max(1e-6, float(dt)) / max(1e-6, float(block_div)))))
    n_blocks = int(math.ceil(n / block))
    p_blocks = np.array([p_step[i * block:(i + 1) * block].max()
                         for i in range(n_blocks)], dtype=np.float64)
    log_surv = float(np.sum(np.log(np.clip(1.0 - p_blocks, 1e-12, 1.0))))
    p_union = float(np.clip(1.0 - math.exp(log_surv), 0.0, 1.0))

    # 期望首次接触时刻：按块的"首次发生"概率加权，取块内 argmax 所在时刻
    surv = np.concatenate([[1.0], np.cumprod(np.clip(1.0 - p_blocks, 0.0, 1.0))[:-1]])
    w = surv * p_blocks
    tot = float(w.sum())
    if tot > 1e-12:
        t_block = np.array([(i * block + int(np.argmax(p_step[i * block:(i + 1) * block]))
                             + 1) * float(dt) for i in range(n_blocks)])
        first = float((w * t_block).sum() / tot)
    else:
        first = None

    return {"p": p_union, "p_by_step": [round(float(x), 8) for x in p_step],
            "first_contact_s": first, "tau_s": round(tau, 4),
            "block_steps": int(block), "p_max_step": float(p_step.max()),
            "version": ANALYTIC_CONTACT_VERSION}


# ------------------------------------------------------- 未知分支的可达集接触概率
def unknown_contact_probability(
        ego_poses: Sequence[np.ndarray], dims_ego: Sequence[float],
        agent_xy: Sequence[float], agent_vel: Sequence[float],
        dims_other: Sequence[float], dt: float, a_max: float = 4.0,
        agent_yaw: float = 0.0, rho: float = 0.8,
        block_div: float = 2.0, n_steps: int = None) -> Dict[str, Any]:
    """失配分支的高斯扩散代理，均值保持恒速，σ(t) = a_max t² / 4。

    这是启发式尺度。二维各向同性高斯在半径 2σ 内的质量为 1-exp(-2)，
    约 86.5%。分布没有在可达集或失配事件上截断，不能解释为实测条件
    密度或真实接触概率上界。动作变化可能增大或减小其分值。
    """
    poses = list(ego_poses)
    n = int(n_steps or len(poses))
    n = max(1, min(n, len(poses)))
    x0 = np.asarray(agent_xy, dtype=np.float64).reshape(2)
    v0 = np.asarray(agent_vel, dtype=np.float64).reshape(2)
    ts = (np.arange(n) + 1) * float(dt)
    mean = x0[None, :] + v0[None, :] * ts[:, None]
    sig = 0.25 * float(a_max) * ts ** 2                  # 2σ = 可达半径
    cov = [[float(max(1e-4, sg ** 2)), 0.0, float(max(1e-4, sg ** 2))] for sg in sig]
    r = mode_contact_probability(poses[:n], dims_ego, mean.tolist(), dims_other,
                                 dt, cov_profile=cov, rho=rho,
                                 other_yaw0=float(agent_yaw), block_div=block_div)
    r["reach_sigma_last"] = float(sig[-1])
    r["a_max"] = float(a_max)
    return r
