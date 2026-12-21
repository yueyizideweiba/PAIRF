# -*- coding: utf-8 -*-
"""共形预测区域校准（Stage 2.5）。

为什么需要这一层
----------------
03 的可规避性求解把"保守可证性"建立在预测分布 `D_k=(μ_k,Σ_k)` 之上：
`P_hit(u) = Σ_k p_k h_k(u) + r_u`，而 `h_k` 是在 `N(μ_k,Σ_k)` 上做的高斯积分
（见 `solver/analytic_contact.py`）。于是整条链路的"可证"强度，完全取决于
**Σ_k 是否真的覆盖了真值**。

而混合 NLL 训出来的 σ 没有任何覆盖率保证：它是在训练分布上最大化似然的副产品，
跨数据集/跨场景迁移时既可能过宽（风险虚高、到处预警）也可能过窄（风险低估、
漏报）。RiskNet / MTP-GO 一类做法到此为止，`1.96σ 走廊` 只是一个**名义**区间。

本模块用**分裂共形预测**（split conformal）给出有限样本覆盖保证：
在与训练集不相交的校准集上，取非一致性分数的经验分位数 `q̂`，则对交换的新样本

    P( y ∈ ∪_k B(μ_k, q̂·σ_k) ) ≥ 1 − α

保证要求校准与测试分数可交换。逐时位置集合覆盖不能推出整轨覆盖，
更不能把近似高斯积分解释为接触概率上界。录像重叠窗口只报告经验覆盖。

多模态的非一致性分数
--------------------
K 条模态是一个**并集**假设（真值只要落在任意一条的邻域内就算被覆盖），所以取

    s_i = min_k ‖y_i − μ_{i,k}‖_{Σ_k} = min_k ‖y_i − μ_{i,k}‖ / σ_{i,k}

即"到最近模态的标准化距离"。这与下游 `h_k` 的并集语义一致。

逐步校准
--------
预测不确定性随时域增长，单一 q̂ 会让近端过宽、远端过窄。因此**对每个时域步
单独校准** `q̂_t`，得到一条随时域张开的"共形管"，而不是一个全局缩放。

Mondrian（分组）校准
--------------------
`group_by` 支持按数据集/场景类型分组各自校准（Mondrian conformal），这样
环岛与高速不会互相稀释。分组后每组仍各自满足 1−α 覆盖。

归一化（自适应）共形
--------------------
按组校准仍然只给**边缘**覆盖：同一个数据集里，直行跟驰与急转汇入共用一个 q̂，
结果是容易的样本被过度覆盖（区域白白变大、风险虚高）、困难的样本覆盖不足
（风险被低估——这对安全方法更危险）。

归一化共形把非一致性分数再除以一个**难度估计** `u(x)`：

    s_i = min_k ‖y_i − μ_{i,k}‖ / (σ_{i,k} · u(x_i))

于是区间宽度变成 `q̂ · σ · u(x)`，随场景难度自适应伸缩，而覆盖保证**不变**
（只要 `u` 只用当前可观测量算、与真值无关）。难度特征取自运动学与交互：
速度、|横摆角速度|、横向加速度、最近邻距离、邻居数。`u` 用对数线性回归拟合
"该样本的预测误差相对基准的倍数"，再截断到 [u_min, u_max] 防止退化。
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CONFORMAL_FORMAT = "avf-conformal-region/1.1.0"
DEFAULT_ALPHA = 0.05

# 难度特征的顺序（落盘与推理必须一致）
DIFFICULTY_FEATURES = ("speed", "abs_yaw_rate", "abs_lat_acc",
                       "inv_min_gap", "n_neighbors")
U_MIN, U_MAX = 0.4, 3.0


class ConformalError(ValueError):
    pass


def nonconformity(pred_modes_xy: np.ndarray, sigma: np.ndarray,
                  truth_xy: np.ndarray) -> np.ndarray:
    """逐步非一致性分数 s_t = min_k ‖y_t − μ_{k,t}‖ / σ_{k,t}。

    pred_modes_xy : [K, T, 2]
    sigma         : [K, T] 或 [K]（后者按步广播）
    truth_xy      : [T, 2]
    返回          : [T]
    """
    mu = np.asarray(pred_modes_xy, dtype=np.float64)
    y = np.asarray(truth_xy, dtype=np.float64)
    sg = np.asarray(sigma, dtype=np.float64)
    if mu.ndim != 3 or mu.shape[2] != 2:
        raise ConformalError("pred_modes_xy 必须是 [K,T,2]，收到 %r" % (mu.shape,))
    K, T = mu.shape[0], mu.shape[1]
    if y.shape[0] < T:
        T = int(y.shape[0])
        mu = mu[:, :T]
    if sg.ndim == 1:
        sg = np.repeat(sg.reshape(K, 1), T, axis=1)
    sg = np.maximum(sg[:, :T], 1e-6)
    d = np.linalg.norm(mu - y[None, :T, :], axis=2)      # [K,T]
    return np.min(d / sg, axis=0)                        # [T]


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """分裂共形的有限样本分位数：ceil((n+1)(1−α))/n 经验分位。

    这个 (n+1) 修正是覆盖保证成立的关键；直接取 (1−α) 经验分位数会在小样本下
    失去保证。n 太小以至于 ceil((n+1)(1−α)) > n 时无法给出有限上界，返回 inf
    并由调用方标 `insufficient`，不静默退化。
    """
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = int(s.size)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - float(alpha))))
    if k > n:
        return float("inf")
    return float(s[k - 1])


def fit(scores_by_sample: Sequence[Sequence[float]], alpha: float = DEFAULT_ALPHA,
        groups: Optional[Sequence[str]] = None,
        min_samples: int = 30) -> Dict[str, Any]:
    """在校准集上拟合逐步（可分组）共形半径缩放 q̂。

    scores_by_sample : [N][T] 每个样本的逐步非一致性分数
    groups           : 长度 N 的分组标签（Mondrian）；None → 单组 "all"
    """
    if not scores_by_sample:
        raise ConformalError("校准集为空")
    arr = np.asarray([list(s) for s in scores_by_sample], dtype=np.float64)
    if arr.ndim != 2:
        raise ConformalError("scores_by_sample 必须是 [N,T]")
    N, T = arr.shape
    g = list(groups) if groups is not None else ["all"] * N
    if len(g) != N:
        raise ConformalError("groups 长度与样本数不一致")
    out: Dict[str, Any] = {"format": CONFORMAL_FORMAT, "alpha": float(alpha),
                           "horizon_steps": int(T), "groups": {},
                           "min_samples": int(min_samples)}
    for name in sorted(set(g)):
        idx = [i for i, x in enumerate(g) if x == name]
        sub = arr[idx]
        finite = np.isfinite(sub)
        q = []
        status = "ok"
        for t in range(T):
            col = sub[:, t][finite[:, t]]
            if col.size < int(min_samples):
                status = "insufficient_samples"
                q.append(float("inf"))
                continue
            q.append(_conformal_quantile(col, alpha))
        if any(not math.isfinite(x) for x in q):
            status = "insufficient_samples" if status != "ok" else "no_finite_quantile"
        out["groups"][str(name)] = {
            "q": [None if not math.isfinite(x) else round(float(x), 6) for x in q],
            "n": int(sub.shape[0]), "status": status}
    out["status"] = ("ok" if all(v["status"] == "ok" for v in out["groups"].values())
                     else "partial")
    return out


def sigma_scale(cal: Dict[str, Any], step: int, group: str = "all") -> Optional[float]:
    """把共形**覆盖半径** q̂ 换算成等效的高斯 σ 缩放。

    为什么不能直接用 q̂ 乘 σ
    -----------------------
    q̂ 定义的是 1−α 覆盖**等值线**的位置：`P(‖y−μ‖ ≤ q̂·σ) ≥ 1−α`。
    而下游 `analytic_contact` 要的是一个**密度**（它对 OBB 区域做高斯积分）。
    若直接令 σ' = q̂·σ，就等于把"95% 半径"当成了"1 个标准差"，密度被额外放大
    约 2.45 倍：实测 rounD 的 σ(3 s) 变成 14 m，碰撞概率在 30 m 范围内恒等于 1，
    风险场整片饱和、可规避集几乎为空。

    正确做法是让新密度的 1−α 等值线**落在** q̂·σ 上。二维各向同性高斯有
    `P(‖x‖ ≤ r) = 1 − exp(−r²/2σ'²)`，故 1−α 分位半径 `r = σ'·√(−2 ln α)`，
    于是

        σ' = q̂·σ / √(−2 ln α)

    α=0.05 时分母为 2.448。这样既保住了覆盖保证（等值线位置不变），
    又让密度本身是可积分的、量级正确的。
    """
    q = radius(cal, step, group)
    if q is None:
        return None
    alpha = float(cal.get("alpha", DEFAULT_ALPHA))
    denom = math.sqrt(max(1e-9, -2.0 * math.log(max(1e-12, alpha))))
    return float(q) / denom


def radius(cal: Dict[str, Any], step: int, group: str = "all") -> Optional[float]:
    """取第 step 步的共形半径缩放 q̂（找不到分组时回退到 'all'，再回退 None）。"""
    if not cal:
        return None
    gs = cal.get("groups") or {}
    blk = gs.get(str(group)) or gs.get("all")
    if not blk:
        return None
    q = blk.get("q") or []
    if not q:
        return None
    i = max(0, min(int(step), len(q) - 1))
    v = q[i]
    return None if v is None else float(v)


def apply_to_batch(batch, cal: Dict[str, Any], group: str = "all",
                   difficulty_feats: Optional[Dict[str, float]] = None):
    """把共形半径作用到一个 PredictionBatch 上（原地修改 sigma/cov）。

    返回 (batch, info)。`info.applied=False` 时表示校准不可用，**不做任何缩放**，
    并给出原因 —— 不静默按 1.0 处理，否则"有没有校准"在产物里看不出来。

    归一化（自适应）共形
    --------------------
    若 `cal` 里带有 `difficulty_model`（`fit_difficulty` 的产物，意味着这份校准
    文件的分位数 q̂ 是在"非一致性分数 / u(x)"上拟合的），且调用方传了
    `difficulty_feats`（当前参与者的速度/横摆角速度/最近邻距离等场景特征），
    就额外乘上 `u(x)`，让区间宽度按场景难度自适应伸缩（仍保住覆盖保证，见模块
    说明）。只要满足下列任一条件就**不**做这一步、只退回 Mondrian（按分组）半径，
    并在 `info` 里如实标注，不静默当作已自适应：
      * 校准文件本身不带 `difficulty_model`（旧式/非自适应校准）；
      * 调用方没能提供 `difficulty_feats`（上游缺 ctx/agent_id）。
    """
    info = {"applied": False, "group": str(group), "format": CONFORMAL_FORMAT}
    if not cal or (cal.get("groups") is None):
        info["reason"] = "no_calibration"
        return batch, info
    qs = []
    for t in range(len(getattr(batch, "modes", []) and batch.modes[0].xy or [])):
        qs.append(sigma_scale(cal, t, group))
    if not qs or all(x is None for x in qs):
        info["reason"] = "no_finite_quantile"
        return batch, info
    fill = next((x for x in qs if x is not None), 1.0)
    qs = [fill if x is None else x for x in qs]

    dm = cal.get("difficulty_model")
    difficulty_applied = False
    u = 1.0
    if dm and dm.get("status") == "ok":
        if difficulty_feats is not None:
            u = difficulty(dm, difficulty_feats)
            qs = [float(q) * u for q in qs]
            difficulty_applied = True
        else:
            info["difficulty_reason"] = "difficulty_feats_missing"
    info["difficulty_applied"] = difficulty_applied
    if difficulty_applied:
        info["difficulty_u"] = round(float(u), 4)
    for m in batch.modes:
        meta = dict(getattr(m, "meta", None) or {})
        prof = meta.get("cov_profile")
        if prof and prof.get("cov"):
            # 模型自带逐步协方差：逐步乘 q̂_t²
            cov = [[c[0] * float(qs[min(t, len(qs) - 1)]) ** 2,
                    c[1] * float(qs[min(t, len(qs) - 1)]) ** 2,
                    c[2] * float(qs[min(t, len(qs) - 1)]) ** 2]
                   for t, c in enumerate(prof["cov"])]
        else:
            # 标量 σ 的模型：用 q̂_t 现场**生成**逐步协方差。
            # 不能把 q̂ 折成一个标量平均值——q̂_t 从 0.04 涨到 9.41，取平均
            # 会把第 1 步的不确定性放大 25 倍、把末步缩小一半，风险场变成
            # 一团均匀的大斑点，既不物理也不好看。
            base = float(m.sigma_m) ** 2
            cov = [[base * float(q) ** 2, 0.0, base * float(q) ** 2] for q in qs]
        meta["cov_profile"] = {"dt": float(getattr(batch, "dt", 0.2)), "cov": cov,
                               "convention": "world_xz (xx, xz, zz)",
                               "source": "conformal"}
        m.meta = meta
        m.cov_xy = [[cov[-1][0], cov[-1][1]], [cov[-1][1], cov[-1][2]]]
        # 标量 σ 保留为**末步**半径（最保守的单值摘要），逐步值在 cov_profile 里
        m.sigma_m = float(m.sigma_m) * float(qs[-1])
    info.update({"applied": True, "sigma_scale_first": round(float(qs[0]), 4),
                 "sigma_scale_last": round(float(qs[-1]), 4),
                 "radius_last": (None if radius(cal, len(qs) - 1, group) is None
                                 else round(float(radius(cal, len(qs) - 1, group)), 4)),
                 "alpha": cal.get("alpha"),
                 "note": ("sigma_scale = q̂/√(−2 ln α)·u(x)：让密度的 1−α 等值线落在 q̂σu(x) 上"
                          if difficulty_applied else
                          "sigma_scale = q̂/√(−2 ln α)：让密度的 1−α 等值线落在 q̂σ 上")})
    return batch, info


def coverage(scores_by_sample: Sequence[Sequence[float]], cal: Dict[str, Any],
             groups: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """在**测试集**上检验经验覆盖率：s_t ≤ q̂_t 的比例，应 ≥ 1−α。"""
    arr = np.asarray([list(s) for s in scores_by_sample], dtype=np.float64)
    N, T = arr.shape
    g = list(groups) if groups is not None else ["all"] * N
    per_step, hit, tot = [], 0, 0
    for t in range(T):
        qt = [radius(cal, t, g[i]) for i in range(N)]
        ok = [1 if (qt[i] is not None and math.isfinite(arr[i, t])
                    and arr[i, t] <= qt[i]) else 0
              for i in range(N) if qt[i] is not None]
        if ok:
            per_step.append(round(float(np.mean(ok)), 4))
            hit += int(sum(ok))
            tot += len(ok)
        else:
            per_step.append(None)
    return {"per_step": per_step,
            "marginal": (round(hit / tot, 4) if tot else None),
            "n": int(N), "target": round(1.0 - float(cal.get("alpha", 0.05)), 4)}


def save(path: str, cal: Dict[str, Any]) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cal, fh, ensure_ascii=False, indent=2)
    return path


def load(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path or not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        cal = json.load(fh)
    if cal.get("format") != CONFORMAL_FORMAT:
        raise ConformalError("不是共形校准文件：%r" % (cal.get("format"),))
    return cal


# --------------------------------------------------------------------- 归一化共形
def difficulty_features(ctx, agent_id: int) -> Dict[str, float]:
    """从**当前可观测量**提取难度特征（不含任何未来信息）。"""
    import math as _m
    frame = int(ctx.frame)
    tr = ctx.tracks.get(int(agent_id)) or {}
    st = tr.get(frame)
    if st is None:
        return {k: 0.0 for k in DIFFICULTY_FEATURES}
    fps = float(getattr(ctx, "fps", 25.0) or 25.0)
    sp = _m.hypot(float(st.velocity[0]), float(st.velocity[1]))
    prev = tr.get(frame - max(1, int(round(fps * 0.2))))
    yaw_rate, lat_acc = 0.0, 0.0
    if prev is not None:
        dt = max(1e-3, (frame - (frame - max(1, int(round(fps * 0.2))))) / fps)
        dyaw = float(st.yaw) - float(prev.yaw)
        dyaw = (dyaw + _m.pi) % (2 * _m.pi) - _m.pi
        yaw_rate = abs(dyaw) / dt
        lat_acc = abs(yaw_rate * sp)
    gaps, n = [], 0
    for tid in getattr(ctx, "track_ids", ()):  # 交互密度
        if int(tid) == int(agent_id):
            continue
        o = (ctx.tracks.get(int(tid)) or {}).get(frame)
        if o is None:
            continue
        d = _m.hypot(o.position[0] - st.position[0], o.position[1] - st.position[1])
        if d <= 50.0:
            n += 1
            gaps.append(d)
    return {"speed": float(sp), "abs_yaw_rate": float(yaw_rate),
            "abs_lat_acc": float(lat_acc),
            "inv_min_gap": float(1.0 / max(2.0, min(gaps) if gaps else 50.0)),
            "n_neighbors": float(n)}


def _design(feats: Sequence[Dict[str, float]]) -> np.ndarray:
    x = np.array([[float(f.get(k, 0.0)) for k in DIFFICULTY_FEATURES] for f in feats],
                 dtype=np.float64)
    return np.hstack([np.ones((x.shape[0], 1)), x])


def fit_difficulty(feats: Sequence[Dict[str, float]],
                   residual_scale: Sequence[float],
                   ridge: float = 1.0) -> Dict[str, Any]:
    """拟合 log u(x) ≈ w·φ(x)，目标是"该样本误差相对中位数的倍数"。

    用对数域最小二乘 + 岭正则；目标取 log，保证 u>0 且对长尾稳健。
    """
    y = np.asarray(residual_scale, dtype=np.float64)
    ok = np.isfinite(y) & (y > 0)
    if ok.sum() < 20:
        return {"status": "insufficient_samples", "n": int(ok.sum())}
    X = _design([feats[i] for i in np.where(ok)[0]])
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-9
    Xn = np.hstack([X[:, :1], (X[:, 1:] - mu) / sd])
    t = np.log(y[ok] / max(1e-9, float(np.median(y[ok]))))
    A = Xn.T @ Xn + float(ridge) * np.eye(Xn.shape[1])
    w = np.linalg.solve(A, Xn.T @ t)
    return {"status": "ok", "w": [float(v) for v in w],
            "mean": [float(v) for v in mu], "std": [float(v) for v in sd],
            "features": list(DIFFICULTY_FEATURES), "n": int(ok.sum()),
            "u_min": U_MIN, "u_max": U_MAX}


def difficulty(model: Optional[Dict[str, Any]], feats: Dict[str, float]) -> float:
    """推理难度乘子 u(x)，截断到 [u_min, u_max]；无模型时恒为 1。"""
    if not model or model.get("status") != "ok":
        return 1.0
    x = np.array([float(feats.get(k, 0.0)) for k in model["features"]], dtype=np.float64)
    xn = (x - np.asarray(model["mean"])) / np.asarray(model["std"])
    v = float(np.asarray(model["w"]) @ np.concatenate([[1.0], xn]))
    return float(np.clip(math.exp(v), model.get("u_min", U_MIN),
                         model.get("u_max", U_MAX)))


def conditional_coverage(scores_by_sample: Sequence[Sequence[float]],
                         cal: Dict[str, Any], strata: Sequence[str],
                         groups: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """按难度分层的覆盖率。边缘覆盖达标但分层覆盖不均，说明区间"该宽的不宽"。"""
    arr = np.asarray([list(s) for s in scores_by_sample], dtype=np.float64)
    N, T = arr.shape
    g = list(groups) if groups is not None else ["all"] * N
    out: Dict[str, Any] = {}
    for name in sorted(set(strata)):
        idx = [i for i in range(N) if strata[i] == name]
        hit = tot = 0
        for i in idx:
            for t in range(T):
                q = radius(cal, t, g[i])
                if q is None or not math.isfinite(arr[i, t]):
                    continue
                tot += 1
                hit += 1 if arr[i, t] <= q else 0
        out[str(name)] = {"coverage": (round(hit / tot, 4) if tot else None),
                          "n": len(idx)}
    vals = [v["coverage"] for v in out.values() if v["coverage"] is not None]
    out["_spread"] = (round(max(vals) - min(vals), 4) if len(vals) > 1 else None)
    out["_worst"] = (round(min(vals), 4) if vals else None)
    return out
