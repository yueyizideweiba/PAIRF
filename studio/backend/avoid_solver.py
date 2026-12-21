# -*- coding: utf-8 -*-
"""模态度规避求解（§3.2 三条概率量的实现）。

把旧问题的"算一个最小减速度 a*，再看它落在哪一档"换成
"在模态分布上，**是否存在**一个可行机动"：

    p_hit0 = Σ_m p_m · 1[ C(m, 无干预) ]
    p_c    = Σ_m p_m · 1[ ∃u ∈ U_c : ¬C(m,u) ]
    p_e    = Σ_m p_m · 1[ ∃u ∈ U_e : ¬C(m,u) ]
    κ      = p_e

恒有 p_c ≤ κ（U_c ⊂ U_e）。这个包含关系是整个分级的理论基础：旧实现判 occurrence
看的是"最坏假设下躲不开"，新判据看的是"存在概率质量 ≥ eps 的世界躲不开"（§3.2）。

性能上的取舍（§8 反模式 5：禁止在模态循环里做二分）
--------------------------------------------------
逐模态只做**阈值判定**（a_comfort / cap_brake 两次 rollout），不做二分求根：
6 模态 × 36 次二分 = 200+ 次 rollout，单帧直接超预算。精确的 a* 仍由调用方
（旧路径）算一次并放进 `decision`，`mode_table` 里的 `a_brake_req` 是**档位值**，
语义是"这个模态至少要哪个档位的能力"，而不是连续根。

单 keep 模态（退化集）走 `precomputed` 快路径：直接复用调用方已经算好的
a_brake / a_lat / 三档位，额外 rollout 次数为 0——这是 T2 逐帧一致的实现基础。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mode_set import Mode, degenerate_modes, is_degenerate, normalize

INF = float("inf")


@dataclass
class ModeSolution:
    """单个模态下的可行性结论（mode_table 的一行）。"""

    mode: str
    prob: float
    t_contact: Optional[float]          # 无干预的接触时间
    a_brake_req: float                  # 档位值：0 / a_comfort / cap_brake / inf
    a_lat_req: float
    feasible_comfort: bool
    feasible_emergency: bool
    binding: str                        # brake / steer / combo / none
    pruned: bool = False                # 早停剪枝（按"必然不可规避"填 False）
    tier: int = 3

    def as_dict(self) -> Dict[str, Any]:
        def r(x, nd=3):
            if x is None:
                return None
            return None if (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)

        return {
            "mode": str(self.mode), "prob": round(float(self.prob), 6),
            "t_contact": r(self.t_contact), "a_brake_req": r(self.a_brake_req),
            "a_lat_req": r(self.a_lat_req),
            "feasible_comfort": bool(self.feasible_comfort),
            "feasible_emergency": bool(self.feasible_emergency),
            "binding": str(self.binding), "pruned": bool(self.pruned),
            "tier": int(self.tier),
        }


@dataclass
class AvoidResult:
    p_hit0: float
    p_c: float
    p_e: float
    kappa: float
    mode_table: List[ModeSolution]
    worst_mode: Optional[str]
    eps: float
    degraded: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "p_hit0": round(float(self.p_hit0), 6),
            "p_c": round(float(self.p_c), 6),
            "p_e": round(float(self.p_e), 6),
            "kappa": round(float(self.kappa), 6),
            "eps": round(float(self.eps), 6),
            "worst_mode": self.worst_mode,
            "mode_table": [m.as_dict() for m in self.mode_table],
            "degraded": self.degraded,
        }


def _pz():
    """延迟导入 phase_zones：phase_zones 反向 import 本模块，顶层 import 会成环。"""
    try:
        import phase_zones as P  # type: ignore
    except Exception:  # noqa: BLE001
        from . import phase_zones as P  # type: ignore
    return P


def _tier_of(a: float, comfort: float, cap: float) -> int:
    """能力档位：1 舒适 / 2 紧急 / 3 不足（与 phase_zones 的三档口径一致）。"""
    if a is None or (isinstance(a, float) and not math.isfinite(a)):
        return 3
    a = float(a)
    if a <= float(comfort) + 1e-9:
        return 1
    if a <= float(cap) + 1e-9:
        return 2
    return 3


def _binding_of(bt: int, st: int, ct: int) -> str:
    """挑卡边界的那一种机动；并列时按 brake < steer < combo（与旧实现同序）。"""
    if min(bt, st, ct) >= 3:
        return "none"
    return sorted((("brake", bt), ("steer", st), ("combo", ct)), key=lambda kv: kv[1])[0][0]


def _brake_threshold_classes(P, m: Mode, pa, va, aa, dims_a, pb, vb, ab, dims_b,
                             params, a_comf: float, cap_brake: float) -> Tuple[float, int]:
    """该模态下"制动要哪一档才躲得开"，返回 (档位值, 档位)。

    只做两次 rollout（舒适/紧急），不做二分。边界容差与长时域复检的语义与
    `min_required_deceleration` 保持一致：cap 仍接触、cap×(1+tol) 能避开 → 记 cap_brake
    （旧实现也把这种情况判成"危险区"而不是"发生区"）；短时域已避开但对方后来撞上来
    （停住后仍被撞）→ 记 inf。
    """
    def _hit(a_x: float) -> bool:
        return P._brake_contact_time(pa, va, aa, dims_a, pb, vb, ab, dims_b, a_x, params,
                                     modes=[m]) is not None

    if not _hit(a_comf):
        # 舒适制动以内就能避免：档位值取 a_comfort（下界，不追精确根）
        return float(a_comf), 1
    if not _hit(cap_brake):
        return float(cap_brake), 2
    tol = float(params.get("boundary_tolerance_ratio", 0.05))
    if bool(params.get("use_brake_buildup", True)) and bool(params.get("boundary_tolerance", True)):
        if not _hit(cap_brake * (1.0 + tol)):
            return float(cap_brake), 2
    # 长时域复检：短时域避开了，但主车停住后对方仍撞上来 → 纯制动不可解
    if bool(params.get("use_brake_buildup", True)) and bool(params.get("stop_collision_check", True)):
        p2 = dict(params)
        p2["horizon_s"] = max(float(p2.get("horizon_s", 4.0)),
                              float(p2.get("stop_horizon_s", 8.0)))
        if P._brake_contact_time(pa, va, aa, dims_a, pb, vb, ab, dims_b, cap_brake, p2,
                                 modes=[m]) is None:
            return float(cap_brake), 2
    return INF, 3


def solve_pair(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, params,
               modes: Optional[Sequence[Mode]] = None,
               precomputed: Optional[Dict[str, Any]] = None) -> AvoidResult:
    """在模态分布上求三个概率量（§3.2），返回 AvoidResult。

    Args:
        modes: 对方运动模态集；None 等价于单 keep 模态（旧行为）。
        precomputed: 调用方已算好的**单 keep 模态**结论（ttc / a_brake / a_lat /
            tier_brake / tier_steer / tier_combo / 两个 cap）。只在该模态集退化时使用，
            用于让"退化 == 旧实现"逐值成立且零额外开销。

    异常安全：任何内部失败都降级为"退化模态 + 旧路径"结论并标 `degraded`（§5.6）。
    """
    eps = float(params.get("residual_risk_eps", 0.05)) if params else 0.05
    try:
        return _solve_impl(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, params,
                           modes, precomputed, eps)
    except Exception as exc:  # noqa: BLE001
        return AvoidResult(0.0, 1.0, 1.0, 1.0, [], None, eps, degraded="solver_exception:%s" % exc)


def _solve_impl(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, params,
                modes, precomputed, eps) -> AvoidResult:
    P = _pz()
    p = P._pair_params(params, dims_a) if isinstance(params, dict) else params
    a_comf = float(p["a_comfort_mps2"])
    cap_brake = float(p["cap_brake_mps2"])
    a_lat_comf = float(p["a_lat_comfort_mps2"])
    cap_lat = float(p["cap_lat_mps2"])
    t_r = float(p["t_reaction_s"])
    clearance = P._lateral_clearance(dims_a, dims_b, p)

    ms = normalize(list(modes)) if modes is not None else degenerate_modes()

    # ---- 退化快路径：单 keep 模态，复用调用方已算好的旧量（逐值一致，零额外 rollout）
    if is_degenerate(ms) and precomputed is not None:
        ttc = precomputed.get("ttc")
        if ttc is None:
            one = ModeSolution(ms[0].name, 1.0, None, 0.0, 0.0, True, True, "none", tier=1)
            return AvoidResult(0.0, 1.0, 1.0, 1.0, [one], None, eps)
        bt = int(precomputed.get("tier_brake", 3))
        st = int(precomputed.get("tier_steer", 3))
        ct = int(precomputed.get("tier_combo", 3))
        tier = max(1, min(bt, st, ct))
        one = ModeSolution(ms[0].name, 1.0, float(ttc),
                           float(precomputed.get("a_brake", INF) if precomputed.get("a_brake") is not None else INF),
                           float(precomputed.get("a_lat", INF) if precomputed.get("a_lat") is not None else INF),
                           bool(tier <= 1), bool(tier <= 2), _binding_of(bt, st, ct), tier=tier)
        return AvoidResult(1.0, 1.0 if tier <= 1 else 0.0, 1.0 if tier <= 2 else 0.0,
                           1.0 if tier <= 2 else 0.0, [one],
                           ms[0].name if tier >= 2 else None, eps)

    # ---- 通用路径 ----
    # 阶段 A：逐模态算接触时间。**不剪枝**——p_hit0 的定义就是"逐模态是否有接触"，
    # 剪掉就等于低报"不干预就撞"的概率，这是安全方向上不能犯的错。
    ttcs: Dict[int, Optional[float]] = {}
    for i, m in enumerate(ms):
        t, _ = P._predict_contact(pa, va, aa, dims_a, pb, vb, ab, dims_b, p, modes=[m])
        ttcs[i] = t

    # 阶段 B：逐模态判可行性（按概率降序）。早停只在显式打开时启用：它会把 p_c/κ
    # 变成**下界**，而这两个量是 F10/F11 曲线的直接数据源，默认必须精确。
    order = sorted(range(len(ms)), key=lambda i: -float(ms[i].prob))
    rows: Dict[int, ModeSolution] = {}
    mass_infeasible_e = 0.0
    pruned_mass = 0.0
    early = bool(p.get("mode_early_stop", False))
    for i in order:
        m = ms[i]
        if early and mass_infeasible_e > eps + 1e-12:
            # 已经能断定 κ < 1-eps（剩余质量全部不可规避也翻不过来）→ 剩余按不可行填
            rows[i] = ModeSolution(m.name, m.prob, ttcs[i], INF, INF, False, False, "none",
                                   pruned=True, tier=3)
            pruned_mass += float(m.prob)
            continue
        if ttcs[i] is None:
            rows[i] = ModeSolution(m.name, m.prob, None, 0.0, 0.0, True, True, "none", tier=1)
            continue
        rows[i] = _solve_mode(P, m, ttcs[i], pa, va, aa, dims_a, pb, vb, ab, dims_b, p,
                              a_comf, cap_brake, a_lat_comf, cap_lat, t_r, clearance)
        r = rows[i]
        if not r.feasible_emergency:
            mass_infeasible_e += float(m.prob)

    table = [rows[i] for i in range(len(ms))]
    p_hit0 = sum(float(r.prob) for r in table if r.t_contact is not None)
    p_c = sum(float(r.prob) for r in table if r.feasible_comfort)
    p_e = sum(float(r.prob) for r in table if r.feasible_emergency)
    # 数值守护：归一化残差可能让 p_c 略超 κ（U_c ⊂ U_e 必须恒成立，见 T4）
    p_c = min(p_c, p_e)
    kappa = p_e
    worst = None
    coll = [r for r in table if r.t_contact is not None]
    if coll:
        bad = [r for r in coll if not r.feasible_emergency]
        worst = max(bad, key=lambda r: r.prob).mode if bad else max(coll, key=lambda r: r.prob).mode
    return AvoidResult(p_hit0, p_c, p_e, kappa, table, worst, eps,
                       extra={"pruned_mass": round(pruned_mass, 6)})


def _solve_mode(P, m: Mode, ttc: float, pa, va, aa, dims_a, pb, vb, ab, dims_b, p,
                a_comf, cap_brake, a_lat_comf, cap_lat, t_r, clearance) -> ModeSolution:
    """单个模态：制动档位 → 横向需求 → 组合机动档位（接触时间由阶段 A 传入）。"""
    a_req, bt = _brake_threshold_classes(P, m, pa, va, aa, dims_a, pb, vb, ab, dims_b,
                                         p, a_comf, cap_brake)
    a_lat = P._a_lat_required(ttc, t_r, clearance, p)
    st = _tier_of(a_lat, a_lat_comf, cap_lat)

    ct, combo = 3, None
    if min(bt, st) >= 2:
        ct, combo = P._combo_tier(pa, va, aa, dims_a, pb, vb, ab, dims_b, p,
                                  clearance, cap_brake, a_comf, a_lat_comf, t_r, modes=[m],
                                  fracs=p.get("mode_combo_fracs"))
    tier = max(1, min(bt, st, ct))
    comfort = bool(tier <= 1)
    emerg = bool(tier <= 2) or comfort          # U_c ⊂ U_e：舒适可行必然紧急可行
    return ModeSolution(m.name, m.prob, float(ttc), float(a_req), float(a_lat),
                        comfort, emerg, _binding_of(bt, st, ct), tier=tier)
