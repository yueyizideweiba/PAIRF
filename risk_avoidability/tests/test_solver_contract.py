# -*- coding: utf-8 -*-
"""Stage 0：旧求解器的契约（p_c/p_e/kappa 语义）必须被钉住。

这些断言不是"新标准"，而是**旧语义的签名**：
  * `p_c ≤ p_e = kappa`（U_c ⊆ U_e 的必要条件）；
  * `p_hit0 ≥ 1 − p_c`；
  * 逐模态表 `mode_table` 存在，且每个模态各有一份可行性判定。

最后一条正是"不符合新框架"的根因：旧实现**逐模态**挑一个能躲的动作，
再把成功概率相加；新框架要求固定同一个候选动作 u，跨全部轨迹假设评估后再比较。
Stage 0 不改它，只把结构事实写成断言，避免后续误以为旧实现已经满足新契约。
"""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

import numpy as np  # noqa: E402
import avoid_solver as A  # noqa: E402
import mode_set as M  # noqa: E402
import phase_zones as P  # noqa: E402
from tests.fixtures import scenarios as S  # noqa: E402


def _solve(case_name: str):
    c = S.by_name(case_name)
    pa, va, aa, da, pb, vb, ab, db, cls = S.pair_args(c)
    p = dict(P.PHASE_PARAMS_DEFAULT, legacy_mode=False, use_mode_posterior=False)
    pr = P._pair_params(p, da)
    modes, _ = M.build_modes(P._pair_params(pr, db), P._modes_context(pa, pb, va, vb, pr))
    res = A.solve_pair(pa, va, aa, da, pb, vb, ab, db, cls, pr, modes=modes, precomputed=None)
    return res


class TestSolverContract(unittest.TestCase):
    def test_probability_identities(self):
        for name in ("no_conflict", "comfort_brake", "emergency_only", "unavoidable"):
            r = _solve(name)
            self.assertLessEqual(r.p_c, r.kappa + 1e-9, name)
            self.assertLessEqual(1.0 - r.p_c, r.p_hit0 + 1e-9, name)
            for v in (r.p_hit0, r.p_c, r.p_e, r.kappa):
                self.assertGreaterEqual(float(v), -1e-9)
                self.assertLessEqual(float(v), 1.0 + 1e-9)

    def test_mode_table_is_per_mode(self):
        r = _solve("emergency_only")
        self.assertEqual(len(r.mode_table), 6)
        for row in r.mode_table:
            d = row.as_dict()
            for k in ("mode", "prob", "feasible_comfort", "feasible_emergency", "tier"):
                self.assertIn(k, d)
        self.assertAlmostEqual(sum(row.prob for row in r.mode_table), 1.0, places=6)

    def test_old_semantics_are_per_mode_best_action(self):
        """结构签名：每个模态各自判可行性（这就是新框架要替换的地方）。"""
        r = _solve("comfort_brake")
        tiers = [row.tier for row in r.mode_table]
        self.assertTrue(all(isinstance(t, int) for t in tiers))
        # 旧实现把"每个模态各自可行"的模态质量相加成 p_c / κ
        self.assertAlmostEqual(r.kappa, r.p_e, places=12)
        self.assertAlmostEqual(r.p_c,
                               sum(row.prob for row in r.mode_table if row.feasible_comfort),
                               places=6)

    def test_legacy_and_v2_paths_are_switched_explicitly(self):
        c = S.by_name("comfort_brake")
        args = S.pair_args(c)
        leg = P.analyze_pair(*args, dict(P.PHASE_PARAMS_DEFAULT))
        v2 = P.analyze_pair(*args, dict(P.PHASE_PARAMS_DEFAULT, legacy_mode=False,
                                        use_mode_posterior=False))
        self.assertIsNone(leg["decision"].get("p_hit0"))
        self.assertIsNotNone(v2["decision"].get("p_hit0"))
        self.assertIn("legacy_tier", v2["decision"])


if __name__ == "__main__":
    unittest.main()
