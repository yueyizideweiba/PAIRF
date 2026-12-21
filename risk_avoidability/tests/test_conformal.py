# -*- coding: utf-8 -*-
"""共形预测区域校准（Stage 2.5）。"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.prediction import conformal as CF  # noqa: E402
from experiments.prediction.predictor import PredictionBatch, TrajectoryMode  # noqa: E402

T = 15


def _scores(n, sigma=1.0, seed=0, steps=T):
    """真值 ~ N(0, sigma²)、预测均值在原点、名义 σ=1 时的非一致性分数。"""
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(n):
        mu = np.zeros((1, steps, 2))
        sg = np.ones((1, steps))
        y = rng.normal(0.0, sigma, (steps, 2))
        out.append(CF.nonconformity(mu, sg, y))
    return out


class TestNonconformity(unittest.TestCase):
    def test_takes_nearest_mode(self):
        """多模态是并集假设：分数取到**最近**模态的距离，不是平均。"""
        mu = np.array([[[10.0, 0.0]] * 3, [[0.0, 0.0]] * 3])   # [K=2,T=3,2]
        sg = np.ones((2, 3))
        y = np.array([[0.2, 0.0]] * 3)
        s = CF.nonconformity(mu, sg, y)
        np.testing.assert_allclose(s, [0.2, 0.2, 0.2], atol=1e-9)

    def test_normalized_by_sigma(self):
        mu = np.zeros((1, 3, 2))
        y = np.array([[2.0, 0.0]] * 3)
        s1 = CF.nonconformity(mu, np.ones((1, 3)), y)
        s2 = CF.nonconformity(mu, np.full((1, 3), 2.0), y)
        np.testing.assert_allclose(s1 / 2.0, s2, atol=1e-9)

    def test_truncates_to_shortest(self):
        mu = np.zeros((1, 5, 2))
        s = CF.nonconformity(mu, np.ones((1, 5)), np.zeros((3, 2)))
        self.assertEqual(len(s), 3)


class TestQuantile(unittest.TestCase):
    def test_finite_sample_correction(self):
        """用 ceil((n+1)(1−α))/n，不是直接的 (1−α) 经验分位。"""
        s = np.arange(1.0, 101.0)          # n=100
        q = CF._conformal_quantile(s, 0.05)
        self.assertEqual(q, 96.0)          # ceil(101*0.95)=96 → s[95]=96

    def test_returns_inf_when_too_few_samples(self):
        """样本不足以给出有限上界时返回 inf，由调用方标注，不静默退化。"""
        self.assertEqual(CF._conformal_quantile(np.arange(5.0), 0.01), float("inf"))
        self.assertEqual(CF._conformal_quantile(np.array([]), 0.1), float("inf"))


class TestCoverageGuarantee(unittest.TestCase):
    def test_marginal_coverage_met_in_distribution(self):
        """可交换样本上，经验覆盖率应达到 1−α。"""
        for alpha in (0.05, 0.1, 0.2):
            cal = CF.fit(_scores(600, seed=1), alpha=alpha)
            cov = CF.coverage(_scores(1500, seed=2), cal)
            self.assertGreaterEqual(cov["marginal"], (1.0 - alpha) - 0.03,
                                    "α=%s 覆盖率 %s 低于目标" % (alpha, cov["marginal"]))

    def test_wider_truth_needs_larger_radius(self):
        """真值分布越宽，校准出的半径越大（σ 名义值不变时）。"""
        q_narrow = CF.fit(_scores(400, sigma=0.5, seed=3))["groups"]["all"]["q"][-1]
        q_wide = CF.fit(_scores(400, sigma=3.0, seed=3))["groups"]["all"]["q"][-1]
        self.assertGreater(q_wide, q_narrow * 2.0)

    def test_mondrian_groups_calibrated_separately(self):
        """分组校准：难组拿到更大的半径，不被易组稀释。"""
        easy, hard = _scores(300, sigma=0.5, seed=4), _scores(300, sigma=4.0, seed=5)
        cal = CF.fit(easy + hard, groups=["easy"] * 300 + ["hard"] * 300)
        self.assertEqual(cal["status"], "ok")
        self.assertGreater(CF.radius(cal, T - 1, "hard"),
                           CF.radius(cal, T - 1, "easy") * 2.0)

    def test_insufficient_samples_flagged_not_silently_defaulted(self):
        cal = CF.fit(_scores(5), alpha=0.05, min_samples=30)
        self.assertEqual(cal["status"], "partial")
        self.assertEqual(cal["groups"]["all"]["status"], "insufficient_samples")
        self.assertIsNone(CF.radius(cal, 0))


class TestApplyToBatch(unittest.TestCase):
    def _batch(self, sigma=1.0):
        modes = [TrajectoryMode(mode_id=0, xy=[[0.0, float(i)] for i in range(T)],
                                prob=1.0, sigma_m=sigma, source="test")]
        b = PredictionBatch(model_type="test", checkpoint_id="u", calibration_id=None,
                            dataset="inD", recording_id=0, ego_id=1, frame=0,
                            horizon_s=3.0, dt=0.2, k=1,
                            coordinate_transform={"origin": [0.0, 0.0], "yaw": 0.0,
                                                  "scale_m": 1.0, "frame": "world_xz"},
                            modes=modes, p_unknown=0.0)
        return b

    def test_scales_sigma_and_reports(self):
        cal = CF.fit(_scores(400, sigma=2.0, seed=6))
        b, info = CF.apply_to_batch(self._batch(1.0), cal)
        self.assertTrue(info["applied"])
        self.assertGreater(b.modes[0].sigma_m, 1.0)

    def test_no_calibration_does_not_silently_scale(self):
        """没有校准时**不缩放**，并给出原因；不能当作 q̂=1 混过去。"""
        b, info = CF.apply_to_batch(self._batch(1.0), None)
        self.assertFalse(info["applied"])
        self.assertEqual(info["reason"], "no_calibration")
        self.assertEqual(b.modes[0].sigma_m, 1.0)

    def test_unknown_group_falls_back_to_all(self):
        cal = CF.fit(_scores(400, seed=7))
        _, info = CF.apply_to_batch(self._batch(), cal, group="没见过的数据集")
        self.assertTrue(info["applied"])


class TestSigmaScaleConversion(unittest.TestCase):
    """q̂ 是覆盖半径，不能直接当 σ 缩放用。"""

    def test_sigma_scale_is_radius_over_chi_quantile(self):
        cal = CF.fit(_scores(400, seed=11), alpha=0.05)
        q = CF.radius(cal, 5)
        s = CF.sigma_scale(cal, 5)
        self.assertAlmostEqual(s, q / math.sqrt(-2.0 * math.log(0.05)), places=9)
        self.assertLess(s, q, "σ 缩放必须小于覆盖半径，否则密度被放大 2.45 倍")

    def test_density_contour_matches_conformal_radius(self):
        """按 σ' 构造的二维高斯，其 1−α 等值线半径应等于 q̂σ。"""
        alpha = 0.05
        cal = CF.fit(_scores(400, seed=12), alpha=alpha)
        q = CF.radius(cal, 7)
        sp = CF.sigma_scale(cal, 7)
        r = sp * math.sqrt(-2.0 * math.log(alpha))
        self.assertAlmostEqual(r, q, places=6)

    def test_none_when_unavailable(self):
        cal = CF.fit(_scores(5), alpha=0.05, min_samples=30)
        self.assertIsNone(CF.sigma_scale(cal, 0))


class TestSaveLoad(unittest.TestCase):
    def test_roundtrip_and_format_guard(self):
        cal = CF.fit(_scores(200, seed=8))
        d = tempfile.mkdtemp()
        p = CF.save(os.path.join(d, "c.json"), cal)
        self.assertEqual(CF.load(p)["groups"]["all"]["q"], cal["groups"]["all"]["q"])
        self.assertIsNone(CF.load(os.path.join(d, "nope.json")))
        import json
        bad = os.path.join(d, "bad.json")
        with open(bad, "w", encoding="utf-8") as fh:
            json.dump({"format": "别的东西"}, fh)
        with self.assertRaises(CF.ConformalError):
            CF.load(bad)


if __name__ == "__main__":
    unittest.main()
