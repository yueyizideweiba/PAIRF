# -*- coding: utf-8 -*-
"""遮挡潜风险：把"看不见"从**弃权**变成**带概率的潜风险模态**（I3 / G2）。

旧实现的缺口
------------
`_best_of_others` 里对不可见参与者是 `continue`——遮挡期完全不判，等价于"看不见 = 安全"。
而鬼探头恰恰是建筑转角、路边绿化带、大车遮挡后最需要预警的场景：把最危险的时段
当成零风险，是结构性的弃权负态。

设计：把遮挡吸收进模态集，而不是新加一个分支
------------------------------------------
1. 从自车中心向遮挡物 OBB 作两条切线，得到**阴影锥**（世界坐标多边形）；
2. 在锥内后半段（遮挡物之后到 `max_range_m`）沿若干候选来车方向采样 `eta` 个**幽灵位姿**，
   每个幽灵朝自车方向以场景典型车速运动；
3. 每个幽灵的出现先验 `p_emerge` 是四个量的乘积：
   (a) 覆盖度：幽灵是否落在锥内且在自车未来走廊内；
   (b) 车道先验：该位置所在车道的历史来车率（缺省用参数 `occlusion_lane_rate`）；
   (c) 时间增益：`1 - exp(-λ_occ · t_occluded)`，遮挡越久越可能有车冒出来；
   (d) 类别先验：VRU / 两轮车 ×1.5。
4. 幽灵作为**额外参与者**与可见主体一起参与 `best_of`（不是替换），
   所以"看得见的更危险"时仍然报可见那一对。

为什么是"概率"而不是"一定"
--------------------------
幽灵是假设，不是观测。所以输出带 `confidence`（可见主体恒为 1.0，幽灵为 `p_emerge`），
当 `p_emerge ≥ 0.5` 时 zone 至少 `warning`——这是"值得减速看一眼前面"的语义，
而不是"确定有车"。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mode_set import Mode

# 遮挡先验的默认参数（都可被 params 覆盖）
DEFAULT_LAMBDA_OCC = 1.2        # 时间增益率（1/s）
DEFAULT_LANE_RATE = 0.7         # 单条车道"有来车"的基础概率
DEFAULT_CLASS_PRIOR = 1.5       # VRU / 两轮车的上调倍数
DEFAULT_MAX_RANGE_M = 35.0      # 阴影锥的最远采样距离
DEFAULT_SAMPLES = 3             # 幽灵个数（性能与表达力的折中）
DEFAULT_SPEED = 8.0             # 幽灵的典型接近车速（m/s）


def _xz(pose) -> np.ndarray:
    m = np.asarray(pose, dtype=np.float64)
    return np.array([float(m[0, 3]), float(m[2, 3])], dtype=np.float64)


def _yaw(pose) -> float:
    m = np.asarray(pose, dtype=np.float64)
    return math.atan2(float(m[0, 2]), float(m[2, 2]))


def obb_corners_xz(pose, dims) -> np.ndarray:
    """OBB 的地面四角（世界坐标，Nx2）。dims 按 [W, H, L]。"""
    m = np.asarray(pose, dtype=np.float64)
    c = _xz(pose)
    fx = np.array([float(m[0, 2]), float(m[2, 2])])      # 前进方向（局部 z）
    n = float(np.linalg.norm(fx))
    fx = fx / n if n > 1e-9 else np.array([0.0, 1.0])
    lx = np.array([-fx[1], fx[0]])                        # 左向（局部 x 的投影）
    hl, hw = 0.5 * float(dims[2]), 0.5 * float(dims[0])
    out = []
    for sl in (-1.0, 1.0):
        for sw in (-1.0, 1.0):
            out.append(c + fx * (sl * hl) + lx * (sw * hw))
    return np.asarray(out, dtype=np.float64)


def shadow_cone(ego_pose, ego_dims, occ_pose, occ_dims,
                max_range_m: float = DEFAULT_MAX_RANGE_M,
                n_arc: int = 9) -> np.ndarray:
    """自车视点被遮挡物挡住形成的阴影锥（世界坐标多边形，Nx2，闭合）。

    做法：把遮挡物的四个角投影成相对自车的方位角，取覆盖它们的最短圆弧
    （[theta_lo, theta_hi]），再以自车为顶点、`max_range_m` 为半径画扇形。
    这不是"真正的"可见性（那是 I14 的高斯占用），是几何代理——本模块只负责
    "看不见的区域在哪里、里面可能有什么"，两者语义不同，别混用。
    """
    e = _xz(ego_pose)
    corners = obb_corners_xz(occ_pose, occ_dims)
    rel = corners - e[None, :]
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    # 用相对首角的归一化角，避免 ±π 处的环绕问题
    a0 = float(ang[0])
    d = (ang - a0 + np.pi) % (2.0 * np.pi) - np.pi
    order = np.argsort(d)
    d_sorted = d[order]
    # 最短圆弧：总跨度 vs 余角
    gap = float(d_sorted[-1] - d_sorted[0])
    if gap <= np.pi:
        th_lo, th_hi = a0 + float(d_sorted[0]), a0 + float(d_sorted[-1])
    else:
        wrap = 2.0 * np.pi - gap
        th_lo, th_hi = a0 + float(d_sorted[-1]), a0 + float(d_sorted[0]) + 2.0 * np.pi
        if wrap > np.pi:
            th_lo, th_hi = a0 + float(d_sorted[0]), a0 + float(d_sorted[-1])
    r = float(max_range_m)
    ts = np.linspace(th_lo, th_hi, max(3, int(n_arc)))
    arc = np.stack([e[0] + r * np.cos(ts), e[1] + r * np.sin(ts)], axis=1)
    poly = np.vstack([e[None, :], arc, e[None, :]])
    return poly


def _occluder_range_along(ego_pose, occ_pose, occ_dims, theta: float) -> float:
    """沿方位 theta 的射线，从自车到遮挡物表面的距离（无交返回 inf）。"""
    e = _xz(ego_pose)
    corners = obb_corners_xz(occ_pose, occ_dims)
    d = np.array([math.cos(theta), math.sin(theta)])
    # 射线-多边形求交：取所有边与射线的参数最小正值
    best = float("inf")
    for i in range(len(corners)):
        p1 = corners[i]
        p2 = corners[(i + 1) % len(corners)]
        e1 = p1 - e
        e2 = p2 - p1
        den = d[0] * e2[1] - d[1] * e2[0]
        if abs(den) < 1e-12:
            continue
        t = (e1[0] * e2[1] - e1[1] * e2[0]) / den
        u = (e1[0] * d[1] - e1[1] * d[0]) / den
        if t > 1e-6 and -1e-9 <= u <= 1.0 + 1e-9:
            best = min(best, float(t))
    return best


def lane_prior(lane_map: Any, x: float, z: float, ego_xy: Sequence[float],
               params: Optional[Dict[str, Any]] = None) -> Optional[float]:
    """车道先验：该位置**能不能**有车来（0 = 不可能来车，None = 无地图信息）。

    判据只做一件事：**幽灵位置附近有没有车道**。有 → 基础来车率；没有 → 0。

    为什么**不**按车道走向打折（第一版做过，已撤回）：
    横穿车道与"指向自车"的方向余弦是 0，按走向打折会把 T-bone 这条最危险的形态
    直接压成 0；而 LaneMap 的方向语义（是行驶方向还是几何切向、单双行）需要拿真实
    地图逐条核对。**错误的符号会静默删掉真实风险**，这个代价不能冒——所以第一版
    只做"在不在路上"这一层，方向/下游连通性留到核对完再上（参数
    `occlusion_lane_require_alignment` 预留给那一步）。

    能力边界：这个先验只回答"**可能**来车吗"，不回答"**现在**有车吗"。
    阴影盖在草地/建筑上 → 0（这是它能带来的全部收益）；
    阴影盖在车道上 → 它给不出"有/没有车"的区分，那必须靠 I14-D 的特权真值标定。
    """
    if lane_map is None:
        return None
    p = dict(params or {})
    try:
        lm = lane_map.nearest(np.array([float(x), 0.0, float(z)]),
                              max_dist=float(p.get("occlusion_lane_map_max_dist_m", 6.0)))
    except Exception:  # noqa: BLE001
        return None
    if lm is None:
        return 0.0
    return float(p.get("occlusion_lane_rate", DEFAULT_LANE_RATE))


def p_emerge(t_occluded_s: float, params: Optional[Dict[str, Any]] = None,
             lane_rate: Optional[float] = None, coverage: float = 1.0,
             cls: Optional[str] = None) -> float:
    """单个幽灵位置的出现先验（四个乘积项，见模块说明）。

    参数（params 可覆盖）：
      occlusion_lambda (0.8) / occlusion_lane_rate (0.5) / occlusion_class_prior (1.5)
    `coverage` 是"该位置在自车未来走廊内"的软覆盖度（0~1）。
    """
    p = dict(params or {})
    lam = max(1e-6, float(p.get("occlusion_lambda", DEFAULT_LAMBDA_OCC)))
    rate = float(p.get("occlusion_lane_rate", DEFAULT_LANE_RATE) if lane_rate is None else lane_rate)
    gain = 1.0 - math.exp(-lam * max(0.0, float(t_occluded_s)))
    cls_prior = float(p.get("occlusion_class_prior", DEFAULT_CLASS_PRIOR)) \
        if str(cls or "").lower() in ("pedestrian", "two_wheeler", "cyclist") else 1.0
    val = max(0.0, min(1.0, float(coverage))) * max(0.0, min(1.0, rate)) * gain * cls_prior
    return float(max(0.0, min(1.0, val)))


def phantom_modes(ego_pose, ego_dims, occ_pose, occ_dims, ctx: Optional[Dict[str, Any]] = None,
                  params: Optional[Dict[str, Any]] = None) -> List[Mode]:
    """在阴影锥内采样幽灵模态（每个 `Mode` 带自己的初始位姿/速度）。

    返回的 Mode 用 `is_phantom=True` 标记，`pose`/`vel`/`dims`/`cls` 携带幽灵的世界状态；
    `prob` 是该幽灵的出现先验（未归一，因为幽灵与可见主体不是互斥事件）。

    采样规则：沿锥内 `eta` 个均匀方位角，取"遮挡物之后 ~ max_range"的 60% 处作为幽灵中心；
    朝向指向自车（`yaw = 方位角 + π`），速度取场景典型接近车速。
    """
    c = dict(ctx or {})
    p = dict(params or {})
    eta = int(p.get("phantom_samples", DEFAULT_SAMPLES))
    eta = max(1, min(8, eta))
    rmax = float(p.get("occlusion_max_range_m", DEFAULT_MAX_RANGE_M))
    t_occ = float(c.get("t_occluded_s", 0.0))
    speed = float(c.get("phantom_speed_mps", p.get("occlusion_phantom_speed_mps", DEFAULT_SPEED)))

    e = _xz(ego_pose)
    corners = obb_corners_xz(occ_pose, occ_dims)
    rel = corners - e[None, :]
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    a0 = float(ang[0])
    d = (ang - a0 + np.pi) % (2.0 * np.pi) - np.pi
    th_lo, th_hi = a0 + float(np.min(d)), a0 + float(np.max(d))
    if th_hi < th_lo:
        th_lo, th_hi = th_hi, th_lo

    out: List[Mode] = []
    for i in range(eta):
        frac = 0.0 if eta == 1 else (i / float(eta - 1))
        # 两端各缩 15%，避免贴着切线边缘（那里几何上退化）
        th = th_lo + (0.15 + 0.70 * frac) * (th_hi - th_lo)
        r_occ = _occluder_range_along(ego_pose, occ_pose, occ_dims, th)
        if not math.isfinite(r_occ):
            r_occ = 0.5 * rmax
        r = min(rmax, max(r_occ + 2.0, 0.6 * rmax))
        x = e[0] + r * math.cos(th)
        z = e[1] + r * math.sin(th)
        yaw_to_ego = math.atan2(e[0] - x, e[1] - z)     # 前向 = (sin, cos)
        pose = np.eye(4, dtype=np.float64)
        cy, sy = math.cos(yaw_to_ego), math.sin(yaw_to_ego)
        pose[0, 0], pose[0, 2] = cy, sy
        pose[2, 0], pose[2, 2] = -sy, cy
        pose[0, 3], pose[2, 3] = x, z
        pose[1, 3] = float(np.asarray(ego_pose, dtype=np.float64)[1, 3])
        cls = str(c.get("phantom_class", "vehicle"))
        dims = list(c.get("phantom_dims") or ([0.7, 1.7, 1.0] if cls == "pedestrian"
                                              else [2.0, 1.6, 4.5]))
        vel = np.array([speed * math.sin(yaw_to_ego), 0.0, speed * math.cos(yaw_to_ego)])
        rate = c.get("lane_rate")
        lmap = c.get("lane_map")
        if lmap is not None:
            # 车道先验逐幽灵算：阴影盖在路上才有来车可能（盖在草地/建筑上 → 0）
            r = lane_prior(lmap, x, z, (e[0], e[1]), p)
            if r is not None:
                rate = r
        prob = p_emerge(t_occ, p, lane_rate=rate, coverage=float(c.get("coverage", 1.0)),
                        cls=cls)
        out.append(Mode(name="phantom", prob=prob, acc_long=0.0, dyaw=0.0, dy_lat=0.0,
                        is_phantom=True, use_observed_acc=False,
                        pose=pose, vel=vel, dims=dims, cls=cls))
    return out


def scene_occlusion_prior(modes: Sequence[Mode]) -> Dict[str, Any]:
    """把一组幽灵模态汇总成 `summary["occlusion"]` 的载荷。

    `p_emerge` 取"至少存在一个幽灵"的概率：`1 - Π(1-p_k)`。
    这个量才是"该减速观察"的依据，单个幽灵的 p_k 只是它的分量。
    """
    ps = [float(m.prob) for m in modes if getattr(m, "is_phantom", False)]
    if not ps:
        return {"p_emerge": 0.0, "n_phantoms": 0, "t_occluded": None, "max_p": 0.0}
    keep = 1.0
    for v in ps:
        keep *= (1.0 - max(0.0, min(1.0, v)))
    return {"p_emerge": float(1.0 - keep), "n_phantoms": len(ps),
            "max_p": float(max(ps)), "t_occluded": None}
