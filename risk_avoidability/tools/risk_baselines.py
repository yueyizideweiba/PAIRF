#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""四个经典风险判据的统一实现：TTC / THW / RSS / NC Field。

对标 RiskNet（Liu et al., TR-E 2026, Table 3）选用的基线集合，并修掉旧
`tools/paper_cases._baselines` 的三个问题：

1. 旧版只看"ego 正前方同向目标"，在 inD/rounD 这类交叉冲突里 TTC 恒为 None，
   基线被白白判死，比较不公平；这里 TTC 改为二维恒速 OBB 预测接触时间。
2. 旧版 RSS 只有高速公路纵向公式；这里改用 RSS 的"非结构化道路/proper response"
   判据——双方各自经过反应时后沿自身航向最大制动至停，取整个制动过程中的最小
   OBB 面间距，在跟驰场景下退化为经典纵向公式，在交叉口仍然有定义。
3. 旧版没有 NC Field。NC Field 即 Kolekar et al. (2020, Nat. Commun.) 的驾驶员
   风险场（DRF）：沿 ego 预期弧线铺一条宽度随纵向距离线性展宽、幅值随距离二次
   增长的高斯脊，与障碍代价图相乘后求和。它只建模前向，缺少后向/侧后向敏感性
   ——这正是 RiskNet 文中指出的 NC Field 的失效模式，必须如实复现而不是修好它。

**分数约定**：所有函数返回"越大越危险"的连续分数，便于在同一误报预算下扫阈值。
原始物理量（秒、米）同时返回，供画图与固定阈值口径使用。

**参数不敏感性**：等误报预算下的比较只依赖分数的序关系，而 ROC 对单调变换不变，
因此下列常数的绝对取值不影响 TPR 的排序结论，只有"场的形状/朝向敏感性"才影响。
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.solver.primitives import obb_gap, pose_from_xz_yaw  # noqa: E402
import phase_zones as _PZ  # noqa: E402


def _overlap(pa, ya, da, pb, yb, db) -> bool:
    """精确 OBB-SAT 接触判定（与求解器同一个谓词）。

    不能用 `obb_gap<=0` 代替：支持半径口径在并排行驶时会给出负 gap，TTC 会被
    这种"假近距"刷成 0，基线被人为抬高/压低，比较就不公平了。
    """
    return bool(_PZ._contact_pred(pose_from_xz_yaw(float(pa[0]), float(pa[1]), ya),
                                  list(da),
                                  pose_from_xz_yaw(float(pb[0]), float(pb[1]), yb),
                                  list(db)))

# ---------------------------------------------------------------- 常量

TTC_HORIZON_S = 5.0        # 二维 TTC 的最大外推时长
TTC_DT = 0.1
RSS_RHO_S = 0.7            # 反应时（与求解器 t_react 一致）
RSS_B_MIN = 4.0            # 自车最小制动能力（保守）
RSS_B_MAX = 7.75           # 他车最大制动能力（与 cap_brake_mps2 一致）
RSS_A_MAX = 2.0            # 反应期内的最大加速度（RSS 定义里的 a_max,accel）
RSS_B_LAT = 1.5            # 横向最小制动能力
RSS_MU_LAT = 0.3           # 横向波动余量 μ（m/s）
DRF_PREVIEW_S = 3.0        # 与本方法预测时域一致
DRF_WIDTH_CURV = 1.0       # 宽度随曲率的增益 a
DRF_WIDTH_SLOPE = 0.05     # 宽度随纵向距离的斜率 b
DRF_WIDTH_BASE = 0.9       # 车道级基础半宽 c (m)
DRF_HEIGHT_K = 1.0         # 幅值增益（只影响绝对值，不影响序）
LAT_MARGIN_M = 0.3


def _xy(st) -> np.ndarray:
    return np.array([float(st.position[0]), float(st.position[1])])


def _vxy(st) -> np.ndarray:
    return np.array([float(st.velocity[0]), float(st.velocity[1])])


def _speed(st) -> float:
    return float(np.hypot(*_vxy(st)))


def _dims(st) -> Sequence[float]:
    d = st.dimensions
    return [float(d[0]), float(d[1]), float(d[2])]


def _fwd(st) -> np.ndarray:
    yaw = float(st.yaw)
    return np.array([math.sin(yaw), math.cos(yaw)])


def _lat(st) -> np.ndarray:
    yaw = float(st.yaw)
    return np.array([math.cos(yaw), -math.sin(yaw)])


# ---------------------------------------------------------------- TTC（二维）

def ttc_2d(ego, others, horizon_s: float = TTC_HORIZON_S,
           dt: float = TTC_DT) -> tuple:
    """恒速外推下两 OBB 首次接触的时间，以及窗口内的最小面间距。

    与一维 TTC 的区别：不要求目标在正前方、不要求同向，因此交叉口与环岛里也
    有定义。恒速假设与 TTC 的原始定义一致（这是 TTC 的固有局限，不做修补）。

    返回 `(ttc, min_gap)`。**同时返回最小面间距不是在"增强"TTC，而是为了不把
    信息白白丢掉**：恒速外推不接触时 TTC 按定义是 +∞，若直接把分数记为 0，
    87% 的帧会并列在同一个取值上，ROC 底部出现一个巨大平台，AUC 被结构性封顶，
    比较就不再是"判据强弱"而是"分数离散度"。最小面间距只用于在这些并列帧之间
    打破次序（见 `all_baselines` 里的 `s_ttc`），不改变任何一帧的 TTC 读数，也
    不会让"要撞上"的帧排到"不会撞"的帧后面。
    """
    pe, ve, ye, de = _xy(ego), _vxy(ego), float(ego.yaw), _dims(ego)
    best = None
    mgap = float("inf")
    n = int(round(horizon_s / dt))
    for o in others:
        po, vo, yo, do = _xy(o), _vxy(o), float(o.yaw), _dims(o)
        for k in range(n + 1):
            t = k * dt
            g = obb_gap(pe + ve * t, ye, de, po + vo * t, yo, do)
            if g < mgap:
                mgap = g
            if g > 0.0:
                continue
            if _overlap(pe + ve * t, ye, de, po + vo * t, yo, do):
                if best is None or t < best:
                    best = t
                break
    return best, (None if not math.isfinite(mgap) else float(mgap))


# ---------------------------------------------------------------- THW

def thw_min(ego, others) -> tuple:
    """与前方同车道目标的时间车头时距，以及前方最近目标的纵向面间距。

    THW 按定义只在"前方、横向重叠"时有意义，这里如实保留该局限。第二个返回值
    只用于在"无同车道前车"的帧之间打破并列（见 `all_baselines`），不改变 THW。
    """
    pe, ye, de = _xy(ego), float(ego.yaw), _dims(ego)
    f, l = _fwd(ego), _lat(ego)
    v = _speed(ego)
    best, fwd_gap = None, float("inf")
    for o in others:
        d = _xy(o) - pe
        lon = float(d @ f)
        if lon <= 0.0:
            continue
        g_lon = max(0.0, lon - 0.5 * (de[2] + _dims(o)[2]))
        if g_lon < fwd_gap:
            fwd_gap = g_lon
        lat = abs(float(d @ l))
        if lat - 0.5 * (de[0] + _dims(o)[0]) > LAT_MARGIN_M:
            continue
        if v < 0.1:
            continue
        gap = max(0.0, obb_gap(pe, ye, de, _xy(o), float(o.yaw), _dims(o)))
        t = gap / v
        if best is None or t < best:
            best = t
    return best, (None if not math.isfinite(fwd_gap) else float(fwd_gap))


# ---------------------------------------------------------------- RSS

def _rss_d_long(v_e: float, v_o: float, rho: float, a_max: float,
                b_min: float, b_max: float) -> float:
    """RSS 同向纵向安全距离（Shalev-Shwartz et al. 2017, Def. 1 / Lemma 2）。

        d = v_e·ρ + ½·a_max·ρ² + (v_e + ρ·a_max)²/(2·b_min) − v_o²/(2·b_max)

    反应期内自车**按最大加速度继续加速**（而不是保持恒速）是 RSS 定义的一部分：
    漏掉 `½a_max ρ²` 与 `ρ·a_max` 两项会让所需距离偏小、违规判少，等于人为削弱
    这条基线。
    """
    v1 = max(0.0, v_e) + rho * a_max
    d = (max(0.0, v_e) * rho + 0.5 * a_max * rho * rho
         + v1 * v1 / (2.0 * b_min) - max(0.0, v_o) ** 2 / (2.0 * b_max))
    return max(0.0, d)


def rss_margin(ego, others, rho: float = RSS_RHO_S, b_min: float = RSS_B_MIN,
               b_max: float = RSS_B_MAX, a_max: float = RSS_A_MAX,
               b_lat: float = RSS_B_LAT, mu_lat: float = RSS_MU_LAT
               ) -> Optional[float]:
    """RSS 安全余量（米），<=0 即处于 RSS 危险情形。取所有目标中的最小值。

    按 RSS 原文做**纵向 / 横向分解**，而不是沿视线投影成一个一维问题：
      * 纵向用自车航向 (fwd) 方向的分量，同向用 `_rss_d_long`，对向（航向差
        >150°，双方都会制动）用对向公式 `(v_e+ρa)²/(2b)+(v_o+ρa)²/(2b)+…`；
      * 横向用自车侧向 (lat) 方向的分量，所需横向距离为双方各自带横向波动余量
        `mu_lat` 的制动位移之和。
    RSS 规定**纵向与横向同时违规**才算危险情形（只有纵向重叠、横向隔着一条车道
    并不危险）。因此余量取两者的较大值：max(d_long_margin, d_lat_margin) <= 0
    才同时违规。沿视线投影的旧写法会把相邻车道的正常超车判成几十米的"违规"，
    污染负样本、抬高阈值，是上一版 RSS 几乎不报警的直接原因之一。
    """
    pe, ve, ye, de = _xy(ego), _vxy(ego), float(ego.yaw), _dims(ego)
    f, l = _fwd(ego), _lat(ego)
    best, best_lon = None, None
    for o in others:
        po, vo, yo, do = _xy(o), _vxy(o), float(o.yaw), _dims(o)
        d = po - pe
        lon, lat = float(d @ f), float(d @ l)
        ve_f, vo_f = float(ve @ f), float(vo @ f)
        ve_l, vo_l = float(ve @ l), float(vo @ l)
        dh = abs((ye - yo + math.pi) % (2.0 * math.pi) - math.pi)
        opposite = dh > math.radians(150.0)

        # --- 纵向
        gap_lon = max(0.0, abs(lon) - 0.5 * (de[2] + do[2]))
        if opposite:
            v1 = abs(ve_f) + rho * a_max
            v2 = abs(vo_f) + rho * a_max
            d_lon = ((abs(ve_f) + v1) / 2.0 * rho + v1 * v1 / (2.0 * b_min)
                     + (abs(vo_f) + v2) / 2.0 * rho + v2 * v2 / (2.0 * b_max))
        elif lon >= 0.0:                 # 目标在前：ego 是后车
            d_lon = _rss_d_long(ve_f, vo_f, rho, a_max, b_min, b_max)
        else:                            # 目标在后：它是后车，ego 是前车
            d_lon = _rss_d_long(vo_f, ve_f, rho, a_max, b_min, b_max)
        m_lon = gap_lon - d_lon

        # --- 横向：双方向彼此靠拢的横向分量
        gap_lat = max(0.0, abs(lat) - 0.5 * (de[0] + do[0]))
        s = 1.0 if lat >= 0 else -1.0
        ve_c = max(0.0, s * ve_l)        # ego 朝目标一侧的横向速度
        vo_c = max(0.0, -s * vo_l)       # 目标朝 ego 一侧的横向速度
        def _lat_disp(v):
            v1 = v + rho * mu_lat
            return (v + v1) / 2.0 * rho + v1 * v1 / (2.0 * b_lat)
        d_lat = _lat_disp(ve_c) + _lat_disp(vo_c)
        m_lat = gap_lat - d_lat

        # 两个方向都违规才是 RSS 危险情形 ⇒ 余量取较大者
        m = max(m_lon, m_lat)
        if best is None or m < best:
            best, best_lon = m, m_lon
    return (best, best_lon) if best is not None else (None, None)


# ---------------------------------------------------------------- NC Field (DRF)

def _yaw_rate(hist: Sequence[Any], fps: float) -> float:
    """用 ego 最近几帧的航向差估曲率；没有历史时返回 0（直线预期轨迹）。"""
    if len(hist) < 3:
        return 0.0
    ys = [float(s.yaw) for s in hist[-5:]]
    ds = []
    for a, b in zip(ys[:-1], ys[1:]):
        ds.append((b - a + math.pi) % (2.0 * math.pi) - math.pi)
    if not ds:
        return 0.0
    return float(np.mean(ds)) * fps


def nc_field(ego, others, hist: Sequence[Any] = (), fps: float = 25.0,
             preview_s: float = DRF_PREVIEW_S, variant: str = "paper") -> float:
    """Kolekar 等 (2020) 驾驶员风险场 (DRF) 的标量风险读数。

    预期轨迹取当前速度与航向角速度决定的圆弧；场在弧线上的幅值沿弧长变化、横向
    按高斯衰减，高斯半宽随弧长线性展宽（并随曲率加宽，对应转向时的不确定性）。
    障碍代价 C 取"投影面积 × (1+接近速度项)"。风险 = Σ_i C_i · DRF(x_i)。

    `variant` 控制幅值沿弧长的形状：
      * `"paper"`（默认）：`(s/s_max)²`，随弧长**二次增长**，与 Kolekar 原文一致
        —— 预视距离随速度增长，跟驰行为由"前车落在更大的 s 上"涌现；
      * `"decay"`：`(1−s/s_max)²`，越近越高。这是直觉上更像"风险"的写法，但不是
        原文模型。

    两个变体都会被评测，报告里取**对该基线更有利**的那个，避免"基线被实现削弱"
    的质疑（见 `runs/benchmark/ncf_variant.json`）。

    只对 ego **前方**（弧长 s>0）且在预视距离 s_max = v·preview_s 内的目标求值，
    如实保留"无后向建模"这一结构性局限 —— 这正是 RiskNet 文中指出的 NC Field
    失效模式，必须保留而不是修好它。
    """
    pe = _xy(ego)
    v = _speed(ego)
    yaw = float(ego.yaw)
    omega = _yaw_rate(hist, fps)
    kappa = omega / v if v > 0.5 else 0.0
    s_max = max(5.0, v * preview_s)
    f, l = _fwd(ego), _lat(ego)
    total = 0.0
    for o in others:
        d = _xy(o) - pe
        lon = float(d @ f)
        lat = float(d @ l)
        if abs(kappa) > 1e-4:
            # 投影到半径 R=1/kappa 的圆弧：弧长 s 与到弧线的径向偏差 e
            R = 1.0 / kappa
            c = pe + l * R            # 圆心（kappa>0 时在 ego 左侧）
            u0 = (pe - c) / max(abs(R), 1e-6)
            w = _xy(o) - c
            r = float(np.hypot(*w))
            e = abs(r - abs(R))
            u1 = w / max(r, 1e-6)
            ang = math.atan2(u0[0] * u1[1] - u0[1] * u1[0], float(u0 @ u1))
            tang = np.array([-u0[1], u0[0]])        # +ang 方向的切向
            s = abs(R) * ang * (1.0 if float(tang @ f) > 0 else -1.0)
        else:
            s, e = lon, abs(lat)
        if s <= 0.0 or s > s_max:
            continue
        sigma = DRF_WIDTH_BASE + (DRF_WIDTH_SLOPE + DRF_WIDTH_CURV * abs(kappa)) * s
        u = s / s_max
        height = DRF_HEIGHT_K * (u * u if variant == "paper" else (1.0 - u) ** 2)
        do = _dims(o)
        # 代价图：投影面积（质量代理）× 接近速度项。原文的 C 含"碰撞后果"因子，
        # 接近速度是最直接的可得代理；不含它时 DRF 对"同速并行"与"高速逼近"
        # 给出相同读数，是明显的信息浪费。
        closing = max(0.0, float((_vxy(ego) - _vxy(o)) @ (d / max(1e-6, float(np.hypot(*d))))))
        cost = (do[0] * do[2]) / (1.8 * 4.5) * (1.0 + closing / 10.0)
        total += cost * height * math.exp(-(e * e) / (2.0 * sigma * sigma))
    return float(total)


# ------------------------------------------- 同预测器消融：TTC/THW 吃预测轨迹

def ttc_thw_from_prediction(ego, batches, ctx, frame, dt: float = 0.2,
                            horizon_s: float = TTC_HORIZON_S) -> tuple:
    """把预测器给出的**最可能模态**当成他车未来轨迹，重算 TTC / THW。

    ego 仍按恒速外推（TTC/THW 本来就不对自车做意图预测，这一点保持不变），
    只把"他车恒速"换成"他车按 QTP 预测走"。于是：

        本方法  vs  这两个量   = 风险表征（可规避集/解析接触/共形）的贡献
        这两个量 vs 原版 TTC/THW = 预测器的贡献

    没有这条消融，"本方法更好"可能只是"本方法用了学习预测器"。

    返回 `(ttc, thw, min_gap, fwd_gap)`，无接触 / 无前车时前两项为 None，
    后两项供 `all_baselines` 用与 `s_ttc`/`s_thw` 完全相同的方式打破并列。
    """
    pe, ve, ye, de = _xy(ego), _vxy(ego), float(ego.yaw), _dims(ego)
    se = _speed(ego)
    f, l = _fwd(ego), _lat(ego)
    n = int(round(horizon_s / dt))
    best_t, best_thw = None, None
    mgap, fwd_gap = float("inf"), float("inf")
    for aid, batch in (batches or {}).items():
        st = (ctx.tracks.get(int(aid)) or {}).get(frame)
        if st is None or not getattr(batch, "modes", None):
            continue
        m = max(batch.modes, key=lambda x: float(x.prob))
        xy = np.asarray(m.xy, dtype=float)
        if xy.ndim != 2 or len(xy) < 2:
            continue
        do = _dims(st)
        bdt = float(getattr(batch, "dt", dt) or dt)
        for k in range(n + 1):
            t = k * dt
            j = min(len(xy) - 1, int(round(t / max(1e-6, bdt))))
            po = xy[j]
            j0 = max(0, j - 1)
            yo = (math.atan2(po[0] - xy[j0][0], po[1] - xy[j0][1])
                  if j > 0 else float(st.yaw))
            qe = pe + ve * t
            g = obb_gap(qe, ye, de, po, yo, do)
            if g < mgap:
                mgap = g
            if g > 0.0:
                continue
            if _overlap(qe, ye, de, po, yo, do):
                if best_t is None or t < best_t:
                    best_t = t
                break
        # THW：预测轨迹在 t=0 处落在 ego 前方同车道时的车头时距
        d0 = np.asarray(xy[0], dtype=float) - pe
        lon, lat = float(d0 @ f), float(d0 @ l)
        if lon > 0.0:
            g_lon = max(0.0, lon - 0.5 * (de[2] + do[2]))
            if g_lon < fwd_gap:
                fwd_gap = g_lon
            if se > 0.1 and abs(lat) - 0.5 * (de[0] + do[0]) <= LAT_MARGIN_M:
                gap = max(0.0, obb_gap(pe, ye, de, xy[0], float(st.yaw), do))
                tt = gap / se
                if best_thw is None or tt < best_thw:
                    best_thw = tt
    # 与 s_ttc/s_thw 用**同样**的方式打破并列。消融分支若在无定义帧一律记 0，
    # 就会出现本文 1.3 节所说的"ROC 底部大平台"，TTC+QTP 的 AUC 会被打分构造
    # 而不是预测器质量决定，消融结论随之失效。
    return (best_t, best_thw,
            None if not math.isfinite(mgap) else float(mgap),
            None if not math.isfinite(fwd_gap) else float(fwd_gap))


# ---------------------------------------------------------------- 统一入口

TIE_CAP = 0.2            # 无定义帧的分数上限，必须 ≤ 1/TTC 的最小可能值
TIE_SCALE_M = 25.0


def time_score(t, gap, cap: float = TIE_CAP) -> float:
    """把"时间型判据"（TTC/THW）折成越大越危险的分数，并打破无定义帧的并列。

    有定义时取 `1/t`（因 `t` 被夹到 ≥0.05，该值 ≥ 20 ≫ cap）；无定义时按间距
    映射到 `(0, cap)`。恒速 TTC 与"吃预测轨迹"的消融分支**共用这一个函数**，
    否则两条路径的打分构造不同，AUC 的差异会被误读成预测器质量的差异。
    """
    if t is not None:
        return float(1.0 / max(float(t), 0.05))
    if gap is None or not math.isfinite(gap):
        return 0.0
    return float(cap * math.exp(-max(0.0, float(gap)) / TIE_SCALE_M))

def all_baselines(ego, others, hist: Sequence[Any] = (), fps: float = 25.0
                  ) -> Dict[str, Any]:
    """返回四个基线的原始量与"越大越危险"的分数。

    分数的构造原则：**保持各判据自身的序关系，同时不让"无定义"的帧大量并列**。
    TTC/THW 在无接触/无前车时按定义是 +∞，若一律记 0，八成以上的帧会落在同一个
    取值上，ROC 底部出现大平台，AUC 被分数离散度而不是判据强弱决定。因此：
      * `s_ttc`：有接触时取 `1/TTC`（≥0.2）；无接触时退化到由最小面间距决定的
        一个**严格小于 0.2** 的量，只在这些帧之间排序，不会越过任何"会撞"的帧；
      * `s_thw`：同理用纵向面间距打破并列；
      * `s_rss`：取 −余量（余量越负越危险）；
      * `s_ncf`：直接用场读数。
    """
    ttc, ttc_gap = ttc_2d(ego, others)
    thw, thw_gap = thw_min(ego, others)
    rss, rss_lon = rss_margin(ego, others)
    ncf = nc_field(ego, others, hist=hist, fps=fps, variant="paper")
    ncf_d = nc_field(ego, others, hist=hist, fps=fps, variant="decay")

    s_ttc = time_score(ttc, ttc_gap)
    s_thw = time_score(thw, thw_gap)
    # RSS 的危险情形要求纵、横同时违规，余量 = max(m_lon, m_lat)。但在同车道跟驰
    # 里横向恒为"完全重叠"，m_lat 是一个几乎不变的小负数，直接用 −余量当分数会
    # 被它钳住、几乎不随间距变化（实测 60→8 m 间距下恒为 0.176）。因此：
    #   违规帧（余量<=0）按**纵向**深度排序，非违规帧按"离违规还有多远"排序。
    # 两段的取值天然不重叠（违规 ≥0、非违规 <0），序关系与 RSS 判据完全一致。
    if rss is None:
        s_rss = 0.0
    elif rss <= 0.0:
        s_rss = float(-rss_lon)
    else:
        s_rss = float(-rss)
    return {
        "ttc": ttc, "thw": thw, "rss": rss, "rss_lon": rss_lon,
        "ncf": ncf, "ncf_decay": ncf_d,
        "s_ttc": float(s_ttc), "s_thw": float(s_thw), "s_rss": float(s_rss),
        "s_ncf": float(ncf), "s_ncf_decay": float(ncf_d),
    }
