# -*- coding: utf-8 -*-
"""Stage 0：六类合成夹具 + 旧链路相态基线（锁死，供后续阶段对比）。"""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

from tests.fixtures import scenarios as S  # noqa: E402
import phase_zones as P  # noqa: E402

# Stage 0 实测得到的旧链路结论（legacy_pairwise_v1）。**这不是新标准**，
# 只是防止后续阶段在无意中改动旧行为；新链路要另立一份期望值。
LEGACY_BASELINE = {
    "no_conflict": "safe",
    "straight_approach": "safe",
    "comfort_brake": "warning",
    "emergency_only": "danger",
    "unavoidable": "occurrence",
    "already_contact": "impact",
}
# v2 链路在 Stage 0 已经可见的差异（记录，不修）：
#   straight_approach: legacy=safe → v2=warning（p_hit0=0.186>ε、p_c=1.0）
V2_BASELINE = {
    "no_conflict": "safe",
    "straight_approach": "warning",
    "comfort_brake": "warning",
    "emergency_only": "danger",
    "unavoidable": "occurrence",
    "already_contact": "impact",
}


class TestFixtures(unittest.TestCase):
    def test_six_unique_cases(self):
        cases = S.cases()
        self.assertEqual(len(cases), 6)
        names = [c["name"] for c in cases]
        self.assertEqual(len(set(names)), 6)
        for c in cases:
            for k in ("ego", "other", "expect_zone", "why"):
                self.assertIn(k, c)
            self.assertEqual(len(c["ego"]["dims"]), 3)
            self.assertEqual(len(c["other"]["dims"]), 3)

    def test_pair_args_shapes(self):
        import numpy as np
        args = S.pair_args(S.by_name("comfort_brake"))
        self.assertEqual(args[0].shape, (4, 4))
        self.assertEqual(np.asarray(args[1]).shape, (3,))
        self.assertEqual(len(args[3]), 3)

    def test_by_name_unknown_raises(self):
        with self.assertRaises(KeyError):
            S.by_name("nope")


class TestLegacyBaseline(unittest.TestCase):
    def setUp(self):
        self.params = dict(P.PHASE_PARAMS_DEFAULT)   # legacy_mode=True（默认）

    def test_legacy_zones_match_stage0_baseline(self):
        got = {}
        for c in S.cases():
            r = P.analyze_pair(*S.pair_args(c), self.params)
            got[c["name"]] = r["zone"]
        self.assertEqual(got, LEGACY_BASELINE)

    def test_fixture_expect_zone_matches_legacy(self):
        # 夹具自带的 expect 必须与实测一致，否则是夹具写错（而不是代码错）
        for c in S.cases():
            self.assertEqual(c["expect_zone"], LEGACY_BASELINE[c["name"]], c["name"])

    def test_contact_case_is_contact(self):
        import phase_zones
        c = S.by_name("already_contact")
        a = S.pair_args(c)
        self.assertTrue(phase_zones._contact_pred(a[0], a[3], a[4], a[7]))

    def test_unavoidable_requires_emergency_beyond_cap(self):
        c = S.by_name("unavoidable")
        r = P.analyze_pair(*S.pair_args(c), self.params)
        d = r.get("decision") or {}
        self.assertEqual(r["zone"], "occurrence")
        # 旧链路：制动需求为 ∞（None 表示能力内不可解），三档位落到 3
        self.assertIsNone(d.get("a_brake_mps2"))
        self.assertEqual(int(d.get("tier_brake", -1)), 3)


class TestV2DivergenceRecorded(unittest.TestCase):
    """v2 与 legacy 的已知差异要在 Stage 0 就被看见，而不是等到 Stage 5 才发现。"""

    def test_v2_zones_snapshot(self):
        params = dict(P.PHASE_PARAMS_DEFAULT, legacy_mode=False, use_mode_posterior=False)
        got = {c["name"]: P.analyze_pair(*S.pair_args(c), params)["zone"] for c in S.cases()}
        self.assertEqual(got, V2_BASELINE)

    def test_v2_emits_new_probability_fields_legacy_does_not(self):
        p_leg = dict(P.PHASE_PARAMS_DEFAULT)
        p_v2 = dict(P.PHASE_PARAMS_DEFAULT, legacy_mode=False, use_mode_posterior=False)
        c = S.by_name("comfort_brake")
        leg = P.analyze_pair(*S.pair_args(c), p_leg)["decision"]
        v2 = P.analyze_pair(*S.pair_args(c), p_v2)["decision"]
        self.assertIsNone(leg.get("p_hit0"))      # 旧链路没有概率量
        for k in ("p_hit0", "p_c", "kappa", "eps"):
            self.assertIn(k, v2)


if __name__ == "__main__":
    unittest.main()
