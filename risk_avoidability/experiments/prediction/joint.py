# -*- coding: utf-8 -*-
"""多参与者联合假设采样（Stage 2，显式近似）。

`PredictionBatch.joint=False` 表示每条预测是**单参与者条件分布**。求解器需要的是
"可追溯的轨迹假设 + 权重"，所以这里提供**加权笛卡尔积**：每个参与者取 top-m 模态，
组合权重 = ∏p_k（独立边际近似），超出 `max_combos` 的尾部质量不丢弃，而是记进
`unrepresented_mass`，由未知分支承担。

近似声明
--------
* 独立边际：不建模参与者之间的交互依赖（谁让谁、同时变道），这是 P1 近似；
* 组合爆炸：`max_combos` 截断只影响"枚举到多细"，不影响质量守恒（尾部进未知）；
* 每条组合带 `agent_ids / mode_ids / weight`，供求解器逐条求值并回溯。
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

JOINT_SCHEMA = "joint-hypotheses/1.0.0"


@dataclass
class JointSample:
    agent_ids: Tuple[int, ...]
    mode_ids: Tuple[int, ...]
    weight: float

    def to_dict(self) -> Dict[str, Any]:
        return {"agent_ids": [int(a) for a in self.agent_ids],
                "mode_ids": [int(m) for m in self.mode_ids],
                "weight": round(float(self.weight), 8)}


@dataclass
class JointHypotheses:
    samples: List[JointSample] = field(default_factory=list)
    unrepresented_mass: float = 0.0
    joint: bool = True
    approximation: str = "independent_marginals"
    schema_version: str = JOINT_SCHEMA

    def check(self, atol: float = 1e-6) -> Dict[str, float]:
        tot = sum(s.weight for s in self.samples)
        if abs(tot + self.unrepresented_mass - 1.0) > atol:
            raise ValueError("联合样本质量不守恒：%.9f + %.9f != 1"
                             % (tot, self.unrepresented_mass))
        return {"represented": tot, "unrepresented": self.unrepresented_mass, "n": len(self.samples)}

    def to_dict(self) -> Dict[str, Any]:
        self.check()
        return {"schema_version": self.schema_version, "joint": True,
                "approximation": self.approximation,
                "samples": [s.to_dict() for s in self.samples],
                "unrepresented_mass": round(float(self.unrepresented_mass), 8),
                "n": len(self.samples),
                "note": "独立边际近似；尾部组合质量进 unknown，不静默丢弃"}


def combine(batches: Sequence[Any], top_m: int = 3, max_combos: int = 64
            ) -> JointHypotheses:
    """把多个参与者的 `PredictionBatch` 组合成联合假设（带质量守恒）。

    质量账：每个参与者只枚举 top-m 模态，枚举质量 = Σp_k（≤ 1 - p_u）；
    组合质量 = ∏ 枚举质量；被 `max_combos` 截掉或没枚举到的部分全部计入
    `unrepresented_mass`，由未知分支承担。**不做重归一化**，否则会虚增已知质量。
    """
    if not batches:
        raise ValueError("没有可组合的预测")
    agent_ids = [int(getattr(b, "ego_id", i)) for i, b in enumerate(batches)]
    per_agent = []
    for b in batches:
        modes = sorted(b.modes, key=lambda m: -m.prob)[:max(1, int(top_m))]
        per_agent.append([(m, float(m.prob)) for m in modes])
    if any(len(p) == 0 for p in per_agent):
        return JointHypotheses(samples=[], unrepresented_mass=1.0)
    covered = 1.0
    for p in per_agent:
        covered *= sum(pw for _, pw in p)
    combos = []
    for combo in itertools.product(*per_agent):
        w = 1.0
        for _, pw in combo:
            w *= pw
        combos.append((w, combo))
    combos.sort(key=lambda x: -x[0])
    keep = combos[:max(1, int(max_combos))]
    samples = [JointSample(agent_ids=tuple(agent_ids),
                           mode_ids=tuple(int(m.mode_id) for m, _ in combo),
                           weight=float(w)) for w, combo in keep]
    kept = sum(s.weight for s in samples)
    out = JointHypotheses(samples=samples,
                          unrepresented_mass=max(0.0, min(1.0, 1.0 - kept)))
    out.check()
    return out
