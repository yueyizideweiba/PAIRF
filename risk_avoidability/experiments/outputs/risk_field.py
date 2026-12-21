# -*- coding: utf-8 -*-
"""时空风险场（Stage 4）：与 03 求解器**同源**的稠密风险表征。

为什么要同源
------------
原实现（文档里写的 `occupancy_field`，实际从未存在）把"空间风险场"定义成
预测占据密度 `R(x)=1−Π(1−p_j(x))`，而决策用的是动作条件碰撞概率
`P_hit(u)=Σ_k p_k h_k(u)+r_u`。两者是**不同的量**：前者只说"他车可能出现在哪"，
后者说"自车按动作 u 走会不会撞上"。论文里写"空间风险表征支撑避撞决策"时，
如果图上画的是前者、决策用的是后者，两者对不上账。

本模块让场与决策共用同一个估计量：把自车**虚拟放置**在网格点 x 上，用
`analytic_contact.mode_contact_probability` 算该位置的接触概率，即

    R(x) = 1 − Π_j (1 − Σ_k p_k · h_k(x, j))

`h_k` 与求解器里的完全是同一个函数。于是场的等值线就是机会约束 `P_hit ≤ ε`
的可行域边界，可以直接画出"概率可规避集" `A_{1−ε}={x: R(x)≤ε}`。

**场值与 p_hit0 的关系（不要误读）**：网格点上的自车是**静止**的，而 `p_hit0`
对应的 u0 是**按当前速度继续行驶**。所以 `R(ego当前位置) ≠ p_hit0`：静止意味着
让出了纵向空间、却也失去了驶离冲突区的机会，实测 rounD f40 为 0.9999 vs 0.72。
场回答的是"若自车停在此处有多危险"（空间风险分布），`p_hit0` 回答的是"按当前
动作走下去有多危险"（决策风险）。两者共享估计量 `h_k`，但条件不同。

确定性对照场（`probabilistic=False`）把 σ 压到一个很小的常数，用于消融图：
展示忽略预测不确定性会让风险区域塌缩成一条细线，从而低估侧向/交叉冲突。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..solver.analytic_contact import mode_contact_probability
from ..solver.primitives import pose_from_xz_yaw

RISK_FIELD_VERSION = "risk-field/1.0.0"


def _static_poses(x: float, z: float, yaw: float, n: int) -> List[np.ndarray]:
    """把自车固定在 (x,z) 处 n 步 —— 场是"若自车在此处"的条件风险。"""
    m = pose_from_xz_yaw(float(x), float(z), float(yaw))
    return [m for _ in range(int(n))]


def compute(ctx, batches: Dict[int, Any], dt: float = 0.2, horizon_s: float = 3.0,
            half_m: float = 30.0, res_m: float = 1.5,
            probabilistic: bool = True,
            deterministic_sigma_m: float = 0.25,
            max_cells: int = 4096,
            center: Optional[Tuple[float, float]] = None,
            half_x: Optional[float] = None,
            half_z: Optional[float] = None) -> Dict[str, Any]:
    """在 ego 周围的网格上计算接触概率场。

    `half_x` / `half_z` 可分别给定，用于**长条形**场景：highD/exiD 的 3 s 预测
    走廊长达 90 m 而路面纵向只有 ~38 m，用正方形网格要么覆盖不全（远端被硬切），
    要么把大半算力花在路面之外。两者都留空时退化为原来的正方形 `half_m`。

    返回 {"grid": [H,W], "extent": (x0,x1,z0,z1), "ego": (x,z,yaw), ...}
    """
    ego_id = int(ctx.ego_id)
    frame = int(ctx.frame)
    ego_st = (ctx.tracks.get(ego_id) or {}).get(frame)
    if ego_st is None:
        return {"status": "unavailable", "reason": "ego_not_visible",
                "version": RISK_FIELD_VERSION}
    cx, cz = (float(ego_st.position[0]), float(ego_st.position[1])) \
        if center is None else (float(center[0]), float(center[1]))
    yaw = float(ego_st.yaw)
    dims_ego = tuple(ego_st.dimensions)
    n_steps = int(max(1, round(float(horizon_s) / float(dt))))

    hx = float(half_m if half_x is None else half_x)
    hz = float(half_m if half_z is None else half_z)
    nx = int(2 * hx / float(res_m)) + 1
    nz = int(2 * hz / float(res_m)) + 1
    if nx * nz > int(max_cells):
        # 等比例放大步长，保持 x/z 两向分辨率一致
        res_m = float(res_m) * math.sqrt(nx * nz / float(max_cells))
        nx = int(2 * hx / res_m) + 1
        nz = int(2 * hz / res_m) + 1
    xs = cx + np.linspace(-hx, hx, nx)
    zs = cz + np.linspace(-hz, hz, nz)
    n = nx

    # 预取每个参与者的模态（均值轨迹 / 概率 / σ / 尺寸）
    agents = []
    for aid, b in (batches or {}).items():
        if int(aid) == ego_id:
            continue
        st = (ctx.tracks.get(int(aid)) or {}).get(frame)
        if st is None:
            continue
        modes = []
        for m in b.modes:
            xy = np.asarray(m.xy[:n_steps], dtype=np.float64)
            if xy.shape[0] < n_steps:
                continue
            sg = float(m.sigma_m) if probabilistic else float(deterministic_sigma_m)
            prof = None
            if probabilistic and getattr(m, "meta", None):
                prof = (m.meta or {}).get("cov_profile")
                prof = (prof or {}).get("cov")
            modes.append((xy, float(m.prob), sg, prof))
        if modes:
            yaw0 = float(st.yaw)
            agents.append((modes, tuple(st.dimensions), yaw0))

    grid = np.zeros((nz, nx), dtype=np.float64)
    if agents:
        for i, zz in enumerate(zs):
            for j, xx in enumerate(xs):
                poses = _static_poses(xx, zz, yaw, n_steps)
                surv = 1.0
                for modes, dims_o, yaw0 in agents:
                    known = 0.0
                    for xy, pk, sg, prof in modes:
                        r = mode_contact_probability(
                            poses, dims_ego, xy, dims_o, dt,
                            sigma_m=sg, cov_profile=(prof if probabilistic else None),
                            other_yaw0=yaw0)
                        known += pk * float(r["p"])
                    surv *= (1.0 - min(1.0, known))
                grid[i, j] = 1.0 - surv
    return {"status": "ok", "version": RISK_FIELD_VERSION,
            "grid": grid, "xs": xs, "zs": zs,
            "extent": (float(xs[0]), float(xs[-1]), float(zs[0]), float(zs[-1])),
            "ego": (cx, cz, yaw), "res_m": float(res_m), "n": int(n),
            "probabilistic": bool(probabilistic),
            "n_agents": len(agents), "horizon_s": float(horizon_s),
            "note": ("R(x)=1−Π_j(1−Σ_k p_k h_k(x,j))，h_k 与求解器同一函数；"
                     "场值=自车位于 x 时的接触概率")}


def avoidable_set(field: Dict[str, Any], epsilon: float) -> Dict[str, Any]:
    """概率可规避集 A_{1−ε} = {x : R(x) ≤ ε} 的掩码与面积占比。"""
    if field.get("status") != "ok":
        return {"status": "unavailable", "reason": field.get("reason")}
    g = np.asarray(field["grid"])
    mask = g <= float(epsilon)
    return {"status": "ok", "mask": mask,
            "area_ratio": float(mask.mean()),
            "epsilon": float(epsilon),
            "cell_area_m2": float(field["res_m"]) ** 2,
            "area_m2": float(mask.sum()) * float(field["res_m"]) ** 2}
