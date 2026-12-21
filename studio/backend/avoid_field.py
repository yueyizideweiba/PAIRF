# -*- coding: utf-8 -*-
"""可规避性场 Φ(x, f)：把"哪里危险"从单个区域环变成**空间场**（I5 / G3）。

旧实现的缺口
------------
多主体只有 `max`：`_best_of_others` 取最严重的一对、其余丢弃。于是"哪里危险"只能靠
一个以自车为中心的同心环近似——两个方向相反的威胁叠加后，场其实不是圆形，而环把它
画成了圆。场把每个参与者的可规避性等值线搬到世界坐标再叠加，回答的是
"**这个位置**上，如果对方在这儿，要什么机动才躲得开"。

三个层，别混用
--------------
    Φ_tier(x,f)  = max_p tier_p(x)              决策用（任一参与者让你危险，就是危险）
    Φ_press(x,f) = Σ_p w_p · 2^(-tier_p(x))     压力/可视化用（可叠加、可比较）
时间传播（**不是 PDE**，§8 反模式 1）：
    Φ_f(x) = max( Φ_raw_f(x), beta · Φ_{f-1}(x - v_ego·dt) )
语义是"风险尾迹沿流向平移并指数衰减"，等价于 advection 的一阶离散近似。

坐标约定
--------
`maneuver_envelope` 的主车系是 (s 前向, y 左向)，与 `pair_geometry` 一致。
等值线**先在该系采样、再逐点转世界坐标**（规格 I11 的硬要求：不许重算一遍）。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

TIER_SAFE, TIER_WARNING, TIER_DANGER = 0, 1, 2

# 调试开关：置 True 时把被吞掉的异常抛出来（默认 False，生产路径要"降级不中断"）
_DEBUG_RAISE = False


def _pz():
    """延迟导入 phase_zones（它反向 import 本模块用于出图数据，顶层会成环）。"""
    try:
        import phase_zones as P  # type: ignore
    except Exception:  # noqa: BLE001
        from . import phase_zones as P  # type: ignore
    return P


def default_grid(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """以自车为中心的地面栅格（世界 x/z）。0.5 m 一格，范围由 max_region_radius_m 决定。"""
    p = dict(params or {})
    res = float(p.get("field_res_m", 0.5))
    r = float(p.get("max_region_radius_m", 40.0))
    nx = int(max(8, min(240, round(2.0 * r / res))))
    nz = int(max(8, min(240, round(2.0 * r / res))))
    return {"x0": -r, "z0": -r, "res": res, "nx": nx, "nz": nz}


def grid_points(grid: Dict[str, Any]) -> np.ndarray:
    """栅格中心点坐标 (N, 2)，列顺序 (x, z)。"""
    x0, z0 = float(grid["x0"]), float(grid["z0"])
    res = float(grid["res"])
    nx, nz = int(grid["nx"]), int(grid["nz"])
    xs = x0 + (np.arange(nx) + 0.5) * res
    zs = z0 + (np.arange(nz) + 0.5) * res
    X, Z = np.meshgrid(xs, zs, indexing="ij")     # (nx, nz)
    return np.stack([X.ravel(), Z.ravel()], axis=1)


def points_in_polygon(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """向量化射线法：判断点是否在（闭合）多边形内。

    先按多边形包围盒筛一遍，再做逐边射线穿越判定——栅格是 100×160 量级，
    不筛的话每帧每对都要对所有点做几十次边判定，会吃掉整个帧预算。
    """
    pts = np.asarray(points, dtype=np.float64)
    P = np.asarray(poly, dtype=np.float64)
    if len(P) < 3 or len(pts) == 0:
        return np.zeros(len(pts), dtype=bool)
    x = pts[:, 0]
    z = pts[:, 1]
    px = P[:, 0]
    pz = P[:, 1]
    bbox = ((x >= px.min()) & (x <= px.max()) & (z >= pz.min()) & (z <= pz.max()))
    inside = np.zeros(len(pts), dtype=bool)
    idx = np.nonzero(bbox)[0]
    if idx.size == 0:
        return inside
    xx, zz = x[idx], z[idx]
    j = len(P) - 1
    acc = np.zeros(idx.size, dtype=bool)
    for i in range(len(P)):
        yi, yj = pz[i], pz[j]
        xi, xj = px[i], px[j]
        dy = (yj - yi)
        dy = dy if abs(dy) > 1e-12 else 1e-12
        cross = ((yi > zz) != (yj > zz)) & (xx < (xj - xi) * (zz - yi) / dy + xi)
        acc ^= cross
        j = i
    inside[idx] = acc
    return inside


def pair_contours_world(pa, va, pb, vb, dims_a, dims_b, class_b, params,
                        n_rays: int = 72) -> Optional[Dict[str, Any]]:
    """把当前帧的两条等值线从主车系转到世界坐标（复用 `maneuver_envelope`，不重算）。

    返回 {level_1, level_2, binding_1, binding_2, pair_xy, v_ego_mps, v_rel_mps, center}；
    位姿退化或包络不可用时返回 None（调用方跳过这一对，不让整帧失败）。
    """
    P = _pz()
    if not bool(params.get("use_maneuver_envelope", True)):
        return None
    try:
        env = P._maneuver_envelope_fields(pa, va, dims_a, pb, vb, dims_b, class_b, params,
                                          n_rays=int(n_rays))
    except Exception:  # noqa: BLE001
        if _DEBUG_RAISE:
            raise
        return None
    if env is None:
        return None
    out = {"level_1": [], "level_2": [], "binding_1": [], "binding_2": []}
    for lvl in (1, 2):
        key = "warning" if lvl == 1 else "danger"
        blk = env.get(key) or {}
        out["level_%d" % lvl] = np.asarray(blk.get("polygon_world") or [], dtype=np.float64)
        out["binding_%d" % lvl] = list(blk.get("binding") or [])
    if len(out["level_1"]) < 3 and len(out["level_2"]) < 3:
        return None
    out["pair_xy"] = [round(float(x), 3) for x in env.get("ego_frame", {}).values()][:4]
    out["v_ego_mps"] = round(float(np.linalg.norm(np.asarray(va, dtype=np.float64))), 3)
    out["v_rel_mps"] = round(float(np.linalg.norm(np.asarray(va, dtype=np.float64)
                                                  - np.asarray(vb, dtype=np.float64))), 3)
    out["center"] = [float(pb[0, 3]), float(pb[2, 3])]
    out["r_warning_m"] = env.get("r_warning_m")
    out["r_danger_m"] = env.get("r_danger_m")
    return out


def field_at_frame(pairs: Sequence[Dict[str, Any]], params, grid: Dict[str, Any],
                   weights: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """叠加一帧的场：返回 tier_max / press（都与 grid 同形，(nz, nx)）。

    `pairs` 的每个元素需有 `contours`（`pair_contours_world` 的返回）与可选 `weight`。
    """
    nx, nz = int(grid["nx"]), int(grid["nz"])
    res = float(grid["res"])
    x0, z0 = float(grid["x0"]), float(grid["z0"])
    pts = grid_points(grid)
    tier_max = np.zeros(len(pts), dtype=np.int8)
    press = np.zeros(len(pts), dtype=np.float64)
    zone_bind = np.zeros(len(pts), dtype=np.int8)
    for k, pr in enumerate(pairs):
        cts = pr.get("contours") if isinstance(pr, dict) else None
        if not cts:
            continue
        w = float(pr.get("weight", 1.0) if isinstance(pr, dict) else 1.0)
        tier = np.zeros(len(pts), dtype=np.int8)
        # level_1 = {tier>=1}（预警边界），level_2 = {tier>=2}（危险边界）
        inside2 = points_in_polygon(pts, cts["level_2"]) if len(cts["level_2"]) >= 3 else None
        inside1 = points_in_polygon(pts, cts["level_1"]) if len(cts["level_1"]) >= 3 else None
        if inside1 is not None:
            tier[inside1] = TIER_WARNING
        if inside2 is not None:
            tier[inside2] = TIER_DANGER
        tier_max = np.maximum(tier_max, tier)
        press += w * np.power(2.0, -tier.astype(np.float64))
    # tier_max：决策用（取最严重）；加权的 press 只用于可视化/指标，不替换 tier_max
    # 栅格顺序：grid_points 用 indexing="ij" 生成 (nx, nz) 再 ravel（x 主序），
    # 所以这里 reshape 回 (nx, nz) 再转置成图像惯用的 (行=z, 列=x)，不能直接 reshape(nz,nx)。
    return {
        "grid": [x0, z0, res, nx, nz],
        "tier_max": tier_max.reshape(nx, nz).T.tolist(),
        "press": np.round(press.reshape(nx, nz).T, 4).tolist(),
        "n_pairs": len(pairs),
    }


def _shift_by(phi: np.ndarray, dx_cells: int, dz_cells: int) -> np.ndarray:
    """把场沿栅格平移（零填充）。dx/dz 是格数（可为负）。"""
    out = np.zeros_like(phi)
    nz, nx = phi.shape
    if dx_cells == 0 and dz_cells == 0:
        return phi.copy()
    xs0, xs1 = (0, nx - dx_cells) if dx_cells > 0 else (-dx_cells, nx)
    xd0, xd1 = (dx_cells, nx) if dx_cells > 0 else (0, nx + dx_cells)
    zs0, zs1 = (0, nz - dz_cells) if dz_cells > 0 else (-dz_cells, nz)
    zd0, zd1 = (dz_cells, nz) if dz_cells > 0 else (0, nz + dz_cells)
    if xs1 <= xs0 or zs1 <= zs0:
        return out
    out[zd0:zd1, xd0:xd1] = phi[zs0:zs1, xs0:xs1]
    return out


def propagate(phi_prev: np.ndarray, phi_raw: np.ndarray, v_ego_world: Sequence[float],
              dt: float, beta: float = 0.9, res: float = 0.5) -> np.ndarray:
    """时间传播：`phi = max(phi_raw, beta * shift(phi_prev, -v_ego*dt))`。

    为什么是"平移 + 衰减"而不是 PDE：场景是事件级、帧数短、要毫秒响应；
    advection 的一阶离散就是这个形式，多解一步只会拖慢并稀释可解释性（§8.1）。
    平移方向取 `-v_ego·dt`：世界在动、场留在原地，所以上一帧的场相对自车要**后退**。
    """
    vx = float(v_ego_world[0]) if len(v_ego_world) > 0 else 0.0
    vz = float(v_ego_world[1]) if len(v_ego_world) > 1 else 0.0
    dx = int(round(-vx * float(dt) / max(1e-6, float(res))))
    dz = int(round(-vz * float(dt) / max(1e-6, float(res))))
    moved = _shift_by(np.asarray(phi_prev, dtype=np.float64), dx, dz) * float(beta)
    return np.maximum(np.asarray(phi_raw, dtype=np.float64), moved)


def field_metrics(tier_seq: Sequence[np.ndarray]) -> Dict[str, float]:
    """场级指标：Temp = 相邻帧场均值向量的相关系数（暴露抖动）。

    规格定义是"区域均值场的帧间自相关"。这里用去均值后的皮尔逊相关；
    某两帧里有常量场时相关无定义，跳过而不是编一个数。
    """
    if len(tier_seq) < 2:
        return {"temp": None, "n": len(tier_seq)}
    cs = []
    for a, b in zip(tier_seq[:-1], tier_seq[1:]):
        va = np.asarray(a, dtype=np.float64).ravel()
        vb = np.asarray(b, dtype=np.float64).ravel()
        va = va - va.mean()
        vb = vb - vb.mean()
        na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        if na < 1e-9 or nb < 1e-9:
            continue
        cs.append(float(np.dot(va, vb) / (na * nb)))
    return {"temp": (round(float(np.mean(cs)), 4) if cs else None), "n": len(cs)}


# ===========================================================================
# 预测驱动的风险源 + 传输算子 + 位置-时间对齐
# ===========================================================================
# 这一层来自四篇参考文献里的两篇（见 docs/长尾场景风险场/）：
#   * DRIFT 的 advection-diffusion-reaction 传输模型与**各向异性高斯核**源项；
#   * Multimodal Prediction-Driven Spatiotemporal Risk Field 的**位置-时间对齐**：
#     预测轨迹的空间重叠不等于交互，必须"同一时刻、同一位置"比较。
# 与规格 §8.1「禁止 PDE」的关系：禁的是引入 PDE 求解器（拖慢 + 稀释可解释性），
# 而这里是一个**显式一步**的欧拉更新（平移 + 可分离高斯扩散 + 衰减 + 源），
# 160×160 栅格实测 < 2 ms/帧，把"毫秒响应"这条前提满足了才用。
# `tier_max` / `press` 的定义不变；本层是**另一个量**（连续风险强度），别混用。

SIGMA_LONG_M = 12.0          # 沿运动方向的核宽度（DRIFT 的 σx）
SIGMA_LAT_M = 3.0            # 横向核宽度（DRIFT 的 σy）
SIGMA_GROWTH_MPS = 0.8       # 不确定性随预测时域增长的斜率（m/s，对应 I13-B）
DIFFUSIVITY_M2S = 1.0        # 基础扩散系数 D0
DECAY_PER_S = 0.35           # 衰减率 λ
ADVECT_SPEED_MPS = 3.0       # 传输速度（risk 尾迹沿流向推进的"流速"）


def _aniso_gauss(pts: np.ndarray, center, vel, sigma_long: float,
                 sigma_lat: float) -> np.ndarray:
    """各向异性高斯：沿速度方向拉长（σ_long），横向收窄（σ_lat）。"""
    d = pts - np.asarray(center, dtype=np.float64)[None, :]
    v = np.asarray(vel, dtype=np.float64).ravel()[:2]
    n = float(np.hypot(v[0], v[1]))
    if n < 1e-6:
        fwd = np.array([0.0, 1.0])
    else:
        fwd = np.array([v[0] / n, v[1] / n])
    perp = np.array([-fwd[1], fwd[0]])
    a = d @ fwd
    b = d @ perp
    return np.exp(-0.5 * ((a / max(1e-6, sigma_long)) ** 2
                          + (b / max(1e-6, sigma_lat)) ** 2))


def source_field(agents: Sequence[Dict[str, Any]], grid: Dict[str, Any],
                 params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """源项 Q(x)：每个参与者一个各向异性高斯核，按权重叠加（DRIFT 式 (3)(4)）。

    `agents` 每项：{center:[x,z], vel:[vx,vz], weight, sigma_scale, occluded}；
    `occluded=True` 的项额外乘 `occlusion_boost`（阴影区里"可能有车"的潜风险）。
    返回与 `field_at_frame` 同形的 (nz, nx) 浮点场。
    """
    p = dict(params or {})
    sl = float(p.get("sigma_long_m", SIGMA_LONG_M))
    st = float(p.get("sigma_lat_m", SIGMA_LAT_M))
    grow = float(p.get("sigma_growth_mps", SIGMA_GROWTH_MPS))
    boost = float(p.get("occlusion_boost", 1.6))
    nx, nz = int(grid["nx"]), int(grid["nz"])
    res = float(grid["res"])
    x0, z0 = float(grid["x0"]), float(grid["z0"])
    acc = np.zeros((nz, nx), dtype=np.float64)
    for a in agents or []:
        c = a.get("center")
        if c is None:
            continue
        w = float(a.get("weight", 1.0))
        if w <= 0.0:
            continue
        horizon = float(a.get("horizon_s", 0.0))
        sc = max(0.05, float(a.get("sigma_scale", 1.0)))
        sl_i = sl * sc + grow * max(0.0, horizon)
        st_i = st * sc + 0.5 * grow * max(0.0, horizon)
        if a.get("occluded"):
            w *= boost
        # 只在该核的包围盒内算 exp：全栅格 25.6k 点 × 每个参与者要 ~8 ms（实测），
        # 而核的支撑只有 3σ；按**各向异性**核在世界轴上的投影取包围盒，
        # 沿运动方向拉长、横向收窄，比"3·max(σ)"松包围盒小一个量级。
        v = a.get("vel") or (0.0, 0.0)
        vn = float(np.hypot(v[0], v[1]))
        fx, fz = (v[0] / vn, v[1] / vn) if vn > 1e-6 else (0.0, 1.0)
        px, pz = -fz, fx
        hx = 3.0 * float(np.hypot(sl_i * fx, st_i * px))
        hz = 3.0 * float(np.hypot(sl_i * fz, st_i * pz))
        i0 = max(0, int(math.floor((c[0] - hx - x0) / res)))
        i1 = min(nx, int(math.ceil((c[0] + hx - x0) / res)) + 1)
        j0 = max(0, int(math.floor((c[1] - hz - z0) / res)))
        j1 = min(nz, int(math.ceil((c[1] + hz - z0) / res)) + 1)
        if i1 <= i0 or j1 <= j0:
            continue
        xs = x0 + (np.arange(i0, i1) + 0.5) * res
        zs = z0 + (np.arange(j0, j1) + 0.5) * res
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        patch = np.stack([X.ravel(), Z.ravel()], axis=1)
        g = _aniso_gauss(patch, c, v, sl_i, st_i).reshape(i1 - i0, j1 - j0).T
        acc[j0:j1, i0:i1] += w * g
    return acc


def _gauss_blur(phi: np.ndarray, sigma_cells: float) -> np.ndarray:
    """可分离高斯模糊（扩散项的显式近似）。

    实现用"按抽头切片累加"而不是 `np.apply_along_axis`：后者是 Python 级逐行循环，
    160×160 上单步要 8.9 ms（实测），而这个写法只用 ~7 次数组加法，<1 ms。
    """
    if sigma_cells <= 1e-6:
        return phi
    r = max(1, int(math.ceil(3.0 * sigma_cells)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_cells) ** 2)
    k /= k.sum()
    out = np.asarray(phi, dtype=np.float64)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            if axis == 0:
                acc += w * p[i:i + out.shape[0], :]
            else:
                acc += w * p[:, i:i + out.shape[1]]
        out = acc
    return out


def propagate_adr(risk_prev: np.ndarray, source: np.ndarray,
                  vflow_world: Sequence[float], dt: float,
                  grid: Dict[str, Any], params: Optional[Dict[str, Any]] = None,
                  shadow: Optional[np.ndarray] = None) -> np.ndarray:
    """显式一步的 advection-diffusion-reaction 更新（DRIFT 式 (1) 的离散化）。

        R <- clamp(R + dt·(D∇²R − v·∇R + Q − λR), 0, 1)

    * 扩散：可分离高斯近似 `D∇²R`（`sigma = sqrt(2·D·dt)/res` 格）；
    * 对流：整场按 `−v·dt` 平移（世界在动、场留在原地，所以位移取负）；
    * 源：`Q = source`（各向异性核）；
    * 衰减：`λR`；**阴影视差**（DRIFT §III-B）：阴影区里衰减被压低，
      让潜风险能累积；阴影退去后衰减恢复，把旧风险清掉。
    """
    p = dict(params or {})
    D = float(p.get("diffusivity_m2s", DIFFUSIVITY_M2S))
    lam = float(p.get("decay_per_s", DECAY_PER_S))
    res = float(grid["res"])
    phi = np.asarray(risk_prev, dtype=np.float64).copy()
    # 扩散
    sigma_cells = math.sqrt(max(0.0, 2.0 * D * float(dt))) / max(1e-6, res)
    phi = _gauss_blur(phi, sigma_cells)
    # 对流（与 `propagate` 同一套世界系约定）
    vx = float(vflow_world[0]) if len(vflow_world) > 0 else 0.0
    vz = float(vflow_world[1]) if len(vflow_world) > 1 else 0.0
    phi = _shift_by(phi, int(round(-vx * float(dt) / max(1e-6, res))),
                    int(round(-vz * float(dt) / max(1e-6, res))))
    # 衰减（阴影区压低）
    lam_map = np.full_like(phi, lam, dtype=np.float64)
    if shadow is not None:
        s = np.asarray(shadow, dtype=np.float64)
        if s.shape == phi.shape:
            lam_map = lam_map * (1.0 - 0.75 * np.clip(s, 0.0, 1.0))
    phi = phi * np.exp(-lam_map * float(dt))
    # 源
    phi = phi + np.asarray(source, dtype=np.float64) * float(dt)
    return np.clip(phi, 0.0, 1.0)


def trajectory_risk(risk_frames: Sequence[Dict[str, Any]], traj_xy: np.ndarray,
                    traj_t: Sequence[float], params: Optional[Dict[str, Any]] = None
                    ) -> Dict[str, Any]:
    """**位置-时间对齐**的候选轨迹风险（Multimodal 那篇的核心贡献）。

    为什么不能只按空间取最大：两条轨迹的空间重叠不构成交互——它们可能在不同时刻
    经过同一个点。这里对轨迹上的每个点 (x_i, t_i)，只在 `t_i` 对应的那一帧风险场上
    采样，再加权积分。

    `risk_frames`：按时间排序的 [{t: 秒, grid: {...}, field: (nz,nx) 数组}, ...]。
    返回 {per_step, mean, max, integral, n}；`integral` 用梯形积分（单位：s）。
    """
    p = dict(params or {})
    traj = np.asarray(traj_xy, dtype=np.float64)
    ts = np.asarray(traj_t, dtype=np.float64)
    if len(traj) == 0 or not risk_frames:
        return {"per_step": [], "mean": 0.0, "max": 0.0, "integral": 0.0, "n": 0}
    # 按时间采样（线性插值；超出两端取最近帧）
    ft = np.asarray([float(fr["t"]) for fr in risk_frames])
    vals = []
    for (x, z), t in zip(traj, ts):
        i = int(np.clip(np.searchsorted(ft, t) - 1, 0, len(ft) - 1))
        j = min(i + 1, len(ft) - 1)
        if ft[j] > ft[i] + 1e-9:
            w = float(np.clip((t - ft[i]) / (ft[j] - ft[i]), 0.0, 1.0))
        else:
            w = 0.0
        acc = 0.0
        for k, ww in ((i, 1.0 - w), (j, w)):
            if ww <= 0.0:
                continue
            g = risk_frames[k]["grid"]
            f = np.asarray(risk_frames[k]["field"], dtype=np.float64)
            gi = (float(x) - float(g["x0"])) / float(g["res"]) - 0.5
            gj = (float(z) - float(g["z0"])) / float(g["res"]) - 0.5
            if f.size == 0:
                continue
            i0 = int(np.clip(math.floor(gi), 0, f.shape[1] - 1))
            j0 = int(np.clip(math.floor(gj), 0, f.shape[0] - 1))
            i1 = min(i0 + 1, f.shape[1] - 1)
            j1 = min(j0 + 1, f.shape[0] - 1)
            fx = float(np.clip(gi - i0, 0.0, 1.0))
            fz = float(np.clip(gj - j0, 0.0, 1.0))
            v = (f[j0, i0] * (1 - fx) * (1 - fz) + f[j0, i1] * fx * (1 - fz)
                 + f[j1, i0] * (1 - fx) * fz + f[j1, i1] * fx * fz)
            acc += ww * v
        vals.append(float(acc))
    arr = np.asarray(vals, dtype=np.float64)
    integral = float(np.trapezoid(arr, ts)) if len(arr) > 1 and hasattr(np, "trapezoid") \
        else float(np.sum(arr) * (float(ts[1] - ts[0]) if len(ts) > 1 else 0.0))
    return {"per_step": [round(float(v), 4) for v in arr], "mean": round(float(arr.mean()), 4),
            "max": round(float(arr.max()), 4), "integral": round(integral, 4), "n": int(len(arr))}


def field_for_scene(tm, actor: int, others: Sequence[int], frame: int,
                    params: Optional[Dict[str, Any]] = None,
                    res_m: float = 0.5, radius_m: float = 32.0, steps: int = 4,
                    max_others: int = 12) -> Dict[str, Any]:
    """给 studio 的**热力图**用：以自车为中心、世界坐标的连续风险场。

    与 `pair_contours_world` 的区别：那个只给"tier 等值线的多边形"，
    画出来就是几个框；这里给**逐格强度**（源项 + 若干步 ADR），
    前端按值着色才像 DRIFT/RiskNet 那种热力图。

    返回 {ok, frame, grid:{x0,z0,res,nx,nz}, field: [[0..255]], vmax, n_agents}。
    """
    import math as _m
    p = dict(params or {})
    pa = tm.get_track_pose(int(actor), int(frame))
    if pa is None:
        return {"ok": False, "reason": "主车在该帧不可见"}
    pa = np.asarray(pa, dtype=np.float64)
    cx, cz = float(pa[0, 3]), float(pa[2, 3])
    r = float(radius_m)
    nx = int(max(8, min(240, round(2.0 * r / float(res_m)))))
    nz = nx
    grid = {"x0": cx - r, "z0": cz - r, "res": float(res_m), "nx": nx, "nz": nz}
    frames = list(range(0, min(int(tm.num_frames), int(frame) + 1)))
    agents = []
    for o in list(others)[:max_others]:
        po = tm.get_track_pose(int(o), int(frame))
        if po is None:
            continue
        po = np.asarray(po, dtype=np.float64)
        vo = _pz()._motion_series(tm, int(o), frames, tm.fps)[1].get(int(frame), np.zeros(3))
        dims_o = tm.get_track_dimensions(int(o))
        vol = float(dims_o[0]) * float(dims_o[1]) * float(dims_o[2]) if len(dims_o) >= 3 else 8.0
        agents.append({"center": [float(po[0, 3]), float(po[2, 3])],
                       "vel": [float(vo[0]), float(vo[2])],
                       "weight": max(0.35, min(2.0, vol / 8.0)),
                       # **必须传 horizon_s**，否则 sigma_growth_mps 永远不起作用
                       # （之前"σ 消融"三档结果完全相同，就是因为它一直是默认 0）
                       "horizon_s": float(p.get("field_horizon_s", 1.5))})
    if not agents:
        return {"ok": False, "reason": "该帧没有参与者"}
    src = source_field(agents, grid, p)
    risk = np.asarray(src, dtype=np.float64).copy()
    for _ in range(max(0, int(steps))):
        risk = propagate_adr(risk, np.asarray(src, dtype=np.float64), [0.0, 0.0], 0.1, grid, p)
    vmax = float(np.max(risk)) if risk.size else 0.0
    if vmax <= 1e-9:
        return {"ok": False, "reason": "场全为 0"}
    q = np.clip(risk / vmax * 255.0, 0, 255).astype(np.uint8)
    return {"ok": True, "frame": int(frame), "grid": grid,
            "field": q.tolist(), "vmax": round(vmax, 6),
            "n_agents": len(agents)}
