# -*- coding: utf-8 -*-
"""时空风险场（Stage 4）：与求解器同源的稠密风险表征。"""
from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.outputs import risk_field as RF  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_action_solver import _batch, _ctx, _state, _static  # noqa: E402


class TestRiskField(unittest.TestCase):
    def _scene(self, ox=0.0, oz=20.0):
        ego = _state(0, 0.0, 0.0, 0.0, 10.0)
        ctx = _ctx(ego, {1: _state(1, ox, oz, 0.0, 0.0)})
        return ctx, {1: _batch(1, [_static(ox, oz)], [1.0], 0.0)}

    def test_hotspot_at_obstacle(self):
        """风险最高点应落在障碍物附近。"""
        ctx, b = self._scene(ox=0.0, oz=20.0)
        f = RF.compute(ctx, b, half_m=30.0, res_m=2.0)
        self.assertEqual(f["status"], "ok")
        g = f["grid"]
        i, j = np.unravel_index(int(np.argmax(g)), g.shape)
        self.assertLess(abs(float(f["xs"][j]) - 0.0), 4.0)
        self.assertLess(abs(float(f["zs"][i]) - 20.0), 4.0)

    def test_far_from_obstacle_is_safe(self):
        ctx, b = self._scene()
        f = RF.compute(ctx, b, half_m=30.0, res_m=2.0)
        g, xs, zs = f["grid"], f["xs"], f["zs"]
        i = int(np.argmin(abs(zs - (-28.0))))
        j = int(np.argmin(abs(xs - (-28.0))))
        self.assertLess(g[i, j], 1e-3)

    def test_probabilistic_wider_than_deterministic(self):
        """消融：忽略预测不确定性会让高风险区域塌缩。

        用 σ=2 m（真实数据上共形校准后的量级；fixture 默认 σ=0.3 与确定性场的
        0.25 太接近，两者会重合，测不出差别）。
        """
        ego = _state(0, 0.0, 0.0, 0.0, 10.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 20.0, 0.0, 0.0)})
        b = {1: _batch(1, [_static(0.0, 20.0)], [1.0], 0.0, sigma_m=2.0)}
        gp = RF.compute(ctx, b, half_m=30.0, res_m=2.0)["grid"]
        gd = RF.compute(ctx, b, half_m=30.0, res_m=2.0, probabilistic=False)["grid"]
        self.assertGreater((gp > 0.05).mean(), (gd > 0.05).mean())

    def test_no_agents_gives_zero_field(self):
        ego = _state(0, 0.0, 0.0, 0.0, 10.0)
        f = RF.compute(_ctx(ego, {}), {}, half_m=10.0, res_m=2.0)
        self.assertEqual(f["status"], "ok")
        self.assertEqual(f["n_agents"], 0)
        self.assertAlmostEqual(float(np.max(f["grid"])), 0.0, places=9)

    def test_ego_excluded_from_its_own_field(self):
        """ego 自己的预测不能算成风险源，否则自车位置恒为 1。"""
        ego = _state(0, 0.0, 0.0, 0.0, 10.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 60.0, 0.0, 0.0)})
        b = {0: _batch(0, [_static(0.0, 0.0)], [1.0], 0.0)}
        f = RF.compute(ctx, b, half_m=10.0, res_m=2.0)
        self.assertEqual(f["n_agents"], 0)

    def test_cell_budget_respected(self):
        ctx, b = self._scene()
        f = RF.compute(ctx, b, half_m=50.0, res_m=0.5, max_cells=400)
        self.assertLessEqual(f["n"] * f["n"], 400)

    def test_unavailable_when_ego_missing(self):
        ego = _state(0, 0.0, 0.0, 0.0, 10.0)
        ctx = _ctx(ego, {})
        ctx = type(ctx)(**{**ctx.__dict__, "ego_id": 999})
        f = RF.compute(ctx, {}, half_m=10.0, res_m=2.0)
        self.assertEqual(f["status"], "unavailable")


class TestAvoidableSet(unittest.TestCase):
    def test_mask_and_area_monotone_in_epsilon(self):
        ego = _state(0, 0.0, 0.0, 0.0, 10.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 20.0, 0.0, 0.0)})
        b = {1: _batch(1, [_static(0.0, 20.0)], [1.0], 0.0)}
        f = RF.compute(ctx, b, half_m=30.0, res_m=2.0)
        a1 = RF.avoidable_set(f, 0.01)
        a2 = RF.avoidable_set(f, 0.20)
        self.assertEqual(a1["status"], "ok")
        self.assertGreaterEqual(a2["area_ratio"], a1["area_ratio"])
        self.assertAlmostEqual(a2["area_m2"],
                               a2["area_ratio"] * f["n"] * f["n"] * f["res_m"] ** 2,
                               places=3)


if __name__ == "__main__":
    unittest.main()
