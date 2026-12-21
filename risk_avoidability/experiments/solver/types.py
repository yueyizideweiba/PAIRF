# -*- coding: utf-8 -*-
"""动作条件求解的数据契约（Stage 3）。

与旧 `avoid_solver` 的根本区别：旧实现给**每个模态**各找一个能躲的动作，再把成功质量相加；
这里固定**同一个动作 u**，跨全部轨迹假设逐样本评估，再比较动作。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

SOLVER_VERSION = "action-conditioned-solver/1.0.0"
PHASE_LABELS = ("impact", "safe", "warning", "danger", "occurrence")


@dataclass
class Action:
    """一个候选动作（白盒动力学参数）。

    纵向：反应 `t_react` 内保持原速；之后用 jerk `jerk` 把减速度拉到 `a_long`。
    横向：在 `duration` 内横移到 `y_lat`（由所需净空反解），期间 `a_lat = 2*y/T²`。
    联合：`a_long` 与 `y_lat` 同时非零，受摩擦圆约束。
    """
    action_id: str
    kind: str                     # keep | brake | steer_left | steer_right | combo
    a_long: float = 0.0           # 目标减速度（m/s²，≥0）
    y_lat: float = 0.0            # 横向净空（m，左正右负）
    t_react: float = 0.7
    jerk: float = 20.0
    duration: float = 1.2         # 横向/动作持续时间
    set_name: str = "custom"      # custom | uc | ue | u0
    steer_penalty: float = 0.0
    lateral_required_accel: Optional[float] = None   # 图口径 2W/T², T=W/v
    lateral_feasible_by_clearance: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"action_id": self.action_id, "kind": self.kind,
                "a_long": round(float(self.a_long), 4),
                "y_lat": round(float(self.y_lat), 4),
                "t_react": round(float(self.t_react), 4),
                "jerk": round(float(self.jerk), 4),
                "duration": round(float(self.duration), 4),
                "set": self.set_name, "steer_penalty": round(float(self.steer_penalty), 4),
                "lateral_required_accel": (None if self.lateral_required_accel is None
                                           else round(float(self.lateral_required_accel), 4)),
                "lateral_feasible_by_clearance": self.lateral_feasible_by_clearance}

    def effort(self) -> float:
        """归一化努力（0..1+）：纵向/横向各按典型上界归一。"""
        return abs(float(self.a_long)) / 8.0 + abs(float(self.y_lat)) / 3.5


@dataclass
class ActionSet:
    uc: List[Action] = field(default_factory=list)
    ue: List[Action] = field(default_factory=list)
    u0: Optional[Action] = None
    notes: List[str] = field(default_factory=list)

    def check_subset(self, atol: float = 1e-9) -> bool:
        """U_c ⊆ U_e：要求每个 U_c 动作都能在 U_e 里找到参数一致的动作。"""
        if not self.uc:
            return True
        for a in self.uc:
            ok = any(abs(a.a_long - b.a_long) <= atol and abs(a.y_lat - b.y_lat) <= atol
                     and abs(a.t_react - b.t_react) <= atol for b in self.ue)
            if not ok:
                return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {"n_uc": len(self.uc), "n_ue": len(self.ue),
                "u0": None if self.u0 is None else self.u0.to_dict(),
                "uc_subset_ue": bool(self.check_subset()),
                "uc": [a.to_dict() for a in self.uc],
                "ue": [a.to_dict() for a in self.ue], "notes": list(self.notes)}


@dataclass
class TrajectoryHypothesis:
    """一条轨迹假设（来自预测模态或遮挡幽灵）。"""
    hypothesis_id: str
    source: str                        # mode | ghost
    xy: List[List[float]]              # [Tf,2] 世界 (x,z)
    prob: float                        # p_k（source=mode）/ source 质量（ghost）
    agent_id: int
    cls: str = "vehicle"
    dimensions: Tuple[float, float, float] = (2.0, 1.6, 4.5)
    sigma_m: float = 0.3
    samples: Optional[List[List[List[float]]]] = None   # mode：分布内样本
    degenerate: bool = False
    provenance: Dict[str, Any] = field(default_factory=dict)

    def as_samples(self, n: int, rng) -> List[List[List[float]]]:
        """返回 n 条样本轨迹：有 `samples` 就用，否则按 sigma 做**时间相关**扰动。

        逐帧独立高斯噪声会让相邻两点的差分出现 10~100 m/s 的假速度，污染
        接触时刻的 Δv/严重度；这里用一阶 Gauss-Markov（ρ=0.8）生成平滑扰动，
        每个时刻的边缘方差仍是 σ²。
        """
        if self.samples:
            return [list(map(list, s)) for s in self.samples]
        if self.degenerate or n <= 1:
            self.degenerate = True
            return [self.xy]
        import numpy as np
        base = np.asarray(self.xy, dtype=np.float64)
        sigma = max(1e-3, float(self.sigma_m))
        rho = 0.8
        out = []
        for _ in range(int(n)):
            eps = rng.normal(0.0, sigma, base.shape)
            walk = np.zeros_like(base)
            walk[0] = eps[0]
            for t in range(1, base.shape[0]):
                walk[t] = rho * walk[t - 1] + math.sqrt(max(0.0, 1.0 - rho * rho)) * eps[t]
            out.append((base + walk).tolist())
        return out


@dataclass
class ActionRisk:
    action: Action
    p_hit: float
    known_hit: float                    # 已知分支的场景聚合命中（1-Π(1-known_j)）
    unknown_risk: float                 # 未知质量对 P_hit 的实际贡献（p_hit-known_hit）
    unknown_mass: float = 0.0           # 潜在未知质量 1-Π(1-r_u_j)，可能因饱和大于贡献
    h_by_mode: Dict[str, float] = field(default_factory=dict)
    n_samples: int = 0
    per_participant: Dict[int, float] = field(default_factory=dict)
    cost: float = 0.0
    feasible_uc: bool = False
    feasible_ue: bool = False
    reject_reason: Optional[str] = None
    n_collisions: int = 0
    collision_dv_mean: Optional[float] = None      # 碰撞样本的平均 Δv（m/s）
    collision_dv_max: Optional[float] = None
    collision_dv_long_mean: Optional[float] = None
    collision_dv_lat_mean: Optional[float] = None
    first_contact_s: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"action": self.action.to_dict(), "p_hit": round(float(self.p_hit), 6),
                "known_hit": round(float(self.known_hit), 6),
                "unknown_risk": round(float(self.unknown_risk), 6),
                "unknown_mass": round(float(self.unknown_mass), 6),
                "h_by_mode": {k: round(float(v), 6) for k, v in self.h_by_mode.items()},
                "n_samples": int(self.n_samples),
                "per_participant": {str(k): round(float(v), 6)
                                    for k, v in self.per_participant.items()},
                "cost": round(float(self.cost), 6),
                "feasible_uc": bool(self.feasible_uc), "feasible_ue": bool(self.feasible_ue),
                "reject_reason": self.reject_reason,
                "n_collisions": int(self.n_collisions),
                "collision_dv_mean": (None if self.collision_dv_mean is None
                                      else round(float(self.collision_dv_mean), 4)),
                "collision_dv_max": (None if self.collision_dv_max is None
                                     else round(float(self.collision_dv_max), 4)),
                "collision_dv_long_mean": (None if self.collision_dv_long_mean is None
                                           else round(float(self.collision_dv_long_mean), 4)),
                "collision_dv_lat_mean": (None if self.collision_dv_lat_mean is None
                                          else round(float(self.collision_dv_lat_mean), 4)),
                "t_epsilon_s": (None if self.first_contact_s is None
                                else round(float(self.first_contact_s), 4)),
                "first_contact_s": (None if self.first_contact_s is None
                                    else round(float(self.first_contact_s), 4))}


@dataclass
class AvoidabilityResult:
    """一次动作条件求解的完整结果（可落盘/可视化）。"""
    solver_version: str = SOLVER_VERSION
    ego_id: int = -1
    frame: int = -1
    horizon_s: float = 4.0
    dt: float = 0.1
    epsilon: float = 0.05
    p_hit0: float = math.nan
    p_hit_min_uc: float = math.nan
    p_hit_min_ue: float = math.nan
    a_c: float = math.nan
    a_e: float = math.nan
    best_uc: Optional[ActionRisk] = None
    best_ue: Optional[ActionRisk] = None
    best_emergency: Optional[ActionRisk] = None
    # u0（无干预）的风险，safe 相态的建议动作直接取它
    _u0_risk: Optional[ActionRisk] = None
    action_risks: List[ActionRisk] = field(default_factory=list)
    phase: str = "occurrence"
    phase_reason: str = ""
    aeb: bool = False
    no_chance_feasible: bool = False
    unknown_policy: str = "reachability"
    unknown_evidence: Optional[Dict[str, Any]] = None
    aggregation: str = "independent_no_hit_product"
    unknown_aggregation: str = "max"
    per_participant: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    quality_flags: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def check(self, atol: float = 1e-6) -> Dict[str, Any]:
        for name in ("p_hit0", "a_c", "a_e"):
            v = float(getattr(self, name))
            if not math.isfinite(v):
                raise ValueError("%s 非有限值" % name)
            if not (-atol <= v <= 1.0 + atol):
                raise ValueError("%s 越界：%r" % (name, v))
        if self.a_c > self.a_e + atol:
            raise ValueError("A_c(%.6f) > A_e(%.6f)：U_c⊆U_e 被破坏" % (self.a_c, self.a_e))
        if self.phase not in PHASE_LABELS:
            raise ValueError("非法相态 %r" % self.phase)
        for r in self.action_risks:
            if not (0.0 - atol <= r.p_hit <= 1.0 + atol):
                raise ValueError("动作 %s 的 P_hit 越界" % r.action.action_id)
            if r.unknown_risk < -atol or r.unknown_risk > 1.0 + atol:
                raise ValueError("动作 %s 的 r_u 越界" % r.action.action_id)
            if r.known_hit + r.unknown_risk > r.p_hit + 10 * atol:
                raise ValueError("动作 %s 的 known+unknown 超过 P_hit" % r.action.action_id)
        return {"p_hit0": self.p_hit0, "a_c": self.a_c, "a_e": self.a_e,
                "gap": self.a_e - self.a_c, "n_actions": len(self.action_risks)}

    def to_dict(self) -> Dict[str, Any]:
        self.check()
        # 图 05「相态→动作」：这里只给建议动作，不执行；闭环 MPC 的最终控制量
        # 仍由 control.mpc 选择并在 plant 执行。safe/warning 用舒适解，
        # danger/occurrence/impact 用紧急解/最低风险动作。
        if self.phase == "safe":
            # safe 的定义就是 p_hit0 ≤ ε：**无干预即可接受**，所以建议动作必须是 u0。
            # 旧实现这里取 best_uc（U_c 里风险最低的动作），于是全程 safe 的窗口也会
            # 输出"右转/制动"的建议；闭环把这个动作真的执行下去，自车被推向邻车，
            # control.phase 反而从 safe 升到 danger（实测 inD f47-51）。
            chosen = self._u0_risk if self._u0_risk is not None else self.best_uc
            source = "u0" if self._u0_risk is not None else "best_uc"
        elif self.phase == "warning" and self.best_uc is not None:
            chosen = self.best_uc
            source = "best_uc"
        elif self.phase in ("danger", "occurrence", "impact"):
            chosen = self.best_ue or self.best_emergency or self.best_uc
            source = "best_ue" if self.best_ue is not None else (
                "best_emergency" if self.best_emergency is not None else "best_uc")
        else:
            chosen, source = None, None
        action = None
        if chosen is not None:
            action = {"action_id": chosen.action.action_id,
                      "kind": chosen.action.kind,
                      "params": chosen.action.to_dict(),
                      "p_hit": round(float(chosen.p_hit), 6),
                      "source": source}
        return {"schema_version": self.solver_version, "ego_id": int(self.ego_id),
                "frame": int(self.frame), "horizon_s": float(self.horizon_s),
                "dt": float(self.dt), "epsilon": float(self.epsilon),
                "p_hit0": round(float(self.p_hit0), 6),
                "p_hit_min_uc": round(float(self.p_hit_min_uc), 6),
                "p_hit_min_ue": round(float(self.p_hit_min_ue), 6),
                "a_c": round(float(self.a_c), 6), "a_e": round(float(self.a_e), 6),
                "best_uc": None if self.best_uc is None else self.best_uc.to_dict(),
                "best_ue": None if self.best_ue is None else self.best_ue.to_dict(),
                "best_emergency": (None if self.best_emergency is None
                                   else self.best_emergency.to_dict()),
                "action": action,
                "actions": [r.to_dict() for r in self.action_risks],
                "phase": self.phase, "phase_reason": self.phase_reason,
                "aeb": bool(self.aeb), "no_chance_feasible": bool(self.no_chance_feasible),
                "unknown_policy": self.unknown_policy,
                "unknown_evidence": self.unknown_evidence,
                "aggregation": self.aggregation,
                "unknown_aggregation": self.unknown_aggregation,
                "per_participant": {str(k): v for k, v in self.per_participant.items()},
                "quality_flags": list(self.quality_flags),
                "diagnostics": self.diagnostics, "warnings": list(self.warnings)}


@dataclass
class PhaseDecision:
    """相态判定（互斥优先级：impact > safe > warning > danger > occurrence）。"""
    phase: str
    reason: str
    p_hit0: float
    a_c: float
    a_e: float
    epsilon: float
    affected_pairs: List[Dict[str, Any]] = field(default_factory=list)
    worst_pair: Optional[Dict[str, Any]] = None
    impact: bool = False
    aeb: bool = False
    no_chance_feasible: bool = False
    quality_flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"phase": self.phase, "reason": self.reason,
                "p_hit0": round(float(self.p_hit0), 6),
                "a_c": round(float(self.a_c), 6), "a_e": round(float(self.a_e), 6),
                "epsilon": float(self.epsilon), "impact": bool(self.impact),
                "aeb": bool(self.aeb), "no_chance_feasible": bool(self.no_chance_feasible),
                "worst_pair": self.worst_pair,
                "affected_pairs": self.affected_pairs[:20],
                "quality_flags": list(self.quality_flags)}
