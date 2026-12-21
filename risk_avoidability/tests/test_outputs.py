# -*- coding: utf-8 -*-
"""Stage 4：空间/时间输出、三种 LRP、残余风险、安全序列化。"""
from __future__ import annotations

import json
import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.outputs import lrp as LRP  # noqa: E402
from experiments.outputs import residual as RES  # noqa: E402
from experiments.outputs import serialize as SER  # noqa: E402
from experiments.outputs import spatial as SP  # noqa: E402
from experiments.outputs import temporal as TP  # noqa: E402
from experiments.scene_contract import (MapData, OcclusionSpec, OnlineContext,  # noqa: E402
                                        TrackState)
from experiments.solver import action_conditioned_solver as ACS  # noqa: E402
from experiments.solver.types import Action, ActionRisk  # noqa: E402
from tests.test_action_solver import _batch, _ctx, _state, _static, DT, HORIZON  # noqa: E402

PARAMS = {"mu": 0.8, "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75,
          "a_comfort_mps2": 3.0, "a_lat_comfort_mps2": 3.0,
          "t_react": 0.7, "jerk_mps3": 20.0}


def _scene(z_other: float, ego_v: float = 12.0):
    ego = _state(0, 0.0, 0.0, 0.0, ego_v)
    ctx = _ctx(ego, {1: _state(1, 0.0, z_other, 0.0, 0.0)})
    batch = _batch(1, [_static(0.0, z_other)], [1.0], 0.0)
    return ctx, batch


class TestSpatial(unittest.TestCase):
    def test_schema_and_consistency(self):
        ctx, batch = _scene(30.0)
        out = SP.evaluate_spatial(ctx, {1: batch}, PARAMS, half_m=6.0, res_m=6.0,
                                  epsilon=0.05, horizon_s=HORIZON, dt=DT,
                                  samples_per_mode=1, max_cells=9)
        self.assertEqual(out["schema_version"], "spatial-avoidability/1.0.0")
        self.assertEqual(out["coordinate_frame"], "world_xz")
        self.assertIn("uncertainty", out)
        self.assertGreaterEqual(out["uncertainty"]["dilation_cells"], 1)
        for k in ("grid", "risk_field", "avoidability_c", "avoidability_e",
                  "omega_c", "omega_e", "danger_envelope", "valid_region",
                  "action_sets", "epsilon"):
            self.assertIn(k, out)
        A = np.asarray(out["avoidability_e"], float)
        P = np.asarray(out["risk_field"], float)
        np.testing.assert_allclose(P, 1.0 - A, atol=1e-9)
        omega = np.asarray(out["omega_e"], bool)
        np.testing.assert_array_equal(omega, (1.0 - A) <= 0.05 + 1e-12)
        # 危险包络 = Ω_e 的补集
        np.testing.assert_array_equal(np.asarray(out["danger_envelope"]["mask"], bool), ~omega)
        self.assertIn("level", out["danger_envelope"])
        self.assertIsNotNone(out["action_sets"]["ue"]["digest"])

    def test_display_params_do_not_change_numbers(self):
        ctx, batch = _scene(30.0)
        a = SP.evaluate_spatial(ctx, {1: batch}, PARAMS, half_m=6.0, res_m=6.0,
                                samples_per_mode=1, max_cells=9)
        b = SP.evaluate_spatial(ctx, {1: batch}, PARAMS, half_m=6.0, res_m=6.0,
                                samples_per_mode=1, max_cells=9,
                                visualization={"alpha": 0.05, "min_prob_shown": 0.6,
                                               "color_clip": [0.2, 0.8]})
        self.assertEqual(a["risk_field"], b["risk_field"])
        self.assertEqual(a["avoidability_c"], b["avoidability_c"])
        self.assertEqual(a["avoidability_e"], b["avoidability_e"])
        self.assertEqual(a["phases"], b["phases"])

    def test_unavailable_without_ego(self):
        ctx, batch = _scene(30.0)
        ctx.tracks[0].clear()
        out = SP.evaluate_spatial(ctx, {1: batch}, PARAMS, half_m=6.0, res_m=6.0)
        self.assertEqual(out["status"], "unavailable")
        self.assertEqual(out["reason"], "ego_not_visible")


class TestAnisotropicEnvelope(unittest.TestCase):
    """04 的包络膨胀必须用协方差主轴，而不是恒定的各向同性方窗。"""

    def _mode(self, cov, meta=None):
        from experiments.prediction.predictor import TrajectoryMode
        return TrajectoryMode(mode_id=0, xy=[[0.0, 0.0]], prob=1.0,
                              sigma_m=1.0, cov_xy=cov, meta=meta or {})

    def _batch(self, mode):
        from types import SimpleNamespace
        return SimpleNamespace(modes=[mode])

    def test_major_minor_from_covariance(self):
        m = self._mode([[9.0, 0.0], [0.0, 1.0]])
        env = SP.prediction_envelope({1: self._batch(m)})
        self.assertAlmostEqual(env["major_m"], 1.96 * 3.0, places=6)
        self.assertAlmostEqual(env["minor_m"], 1.96 * 1.0, places=6)
        self.assertAlmostEqual(env["angle_rad"], 0.0, places=6)

    def test_rotated_covariance_gives_angle(self):
        m = self._mode([[4.0, 3.0], [3.0, 4.0]])   # 45°，主轴 7 / 1
        env = SP.prediction_envelope({1: self._batch(m)})
        self.assertAlmostEqual(env["major_m"], 1.96 * math.sqrt(7.0), places=4)
        self.assertAlmostEqual(abs(env["angle_rad"]), math.pi / 4.0, places=4)

    def test_time_profile_max_is_used(self):
        m = self._mode([[4.0, 0.0], [0.0, 4.0]],
                       meta={"cov_profile": {"cov": [[4.0, 0.0, 4.0],
                                                     [16.0, 0.0, 4.0]]}})
        env = SP.prediction_envelope({1: self._batch(m)})
        self.assertAlmostEqual(env["major_m"], 1.96 * 4.0, places=4)

    def test_ellipse_kernel_is_rotated(self):
        k = SP._ellipse_kernel(3.0, 1.0, math.pi / 2.0)
        r = k.shape[0] // 2
        self.assertTrue(bool(k[r, r]))                    # 中心
        self.assertTrue(bool(k[r + 2, r]))                # 主轴（+z）方向 2 格内
        self.assertTrue(bool(k[r + 3, r]))                # 边界 3 格（含）
        self.assertFalse(bool(k[r, r + 2]))               # 次轴 2 格已在外


class TestTemporal(unittest.TestCase):
    def _sequence(self, z0: float, frames=9, fps=10.0):
        results = []
        for k in range(frames):
            ego = _state(0, 0.0, 12.0 * k / fps, 0.0, 12.0)
            ctx = _ctx(ego, {1: _state(1, 0.0, z0, 0.0, 0.0)})
            batch = _batch(1, [_static(0.0, z0)], [1.0], 0.0)
            r = ACS.solve(ctx, {1: batch}, PARAMS, horizon_s=HORIZON, dt=DT,
                          epsilon=0.05, samples_per_mode=1, min_samples=1)
            results.append((k, r))
        return results

    def test_continuous_conflict_series(self):
        seq = self._sequence(40.0)
        out = TP.evaluate_sequence(seq, fps=10.0, t_react=0.7, epsilon=0.05)
        self.assertEqual(out["schema_version"], "temporal-avoidability/1.0.0")
        phases = [r["phase"] for r in out["series"]]
        self.assertIn("warning", phases)
        self.assertTrue(phases[0] in ("safe", "warning", "danger"))
        # A_c 随接近下降（允许平台），WCS 非负
        ac = [r["a_c"] for r in out["series"]]
        self.assertGreaterEqual(ac[0] + 1e-9, ac[-1])
        if out["wcs"] is not None:
            self.assertGreaterEqual(out["wcs"], 0.0)
        # 相态互斥标签
        for r in out["series"]:
            self.assertIn(r["phase"], ("safe", "warning", "danger", "occurrence", "impact"))

    def test_boundaries_and_criterion_lrp(self):
        seq = self._sequence(40.0)
        out = TP.evaluate_sequence(seq, fps=10.0, t_react=0.7, epsilon=0.05)
        b = out["boundaries"]
        if b["first_occurrence"] is not None and out["criterion_lrp"] is not None:
            self.assertLess(out["criterion_lrp"], b["first_occurrence"])
        if out["tai"] is not None:
            self.assertGreaterEqual(out["tai"], 0.0)
        st = out["criterion_lrp_status"]
        self.assertIn(st, ("ok", "censored", "impact_first", "unavailable"))

    def test_censored_returns_null_with_reason(self):
        seq = self._sequence(400.0, frames=5)
        out = TP.evaluate_sequence(seq, fps=10.0, t_react=0.7, epsilon=0.05)
        self.assertIsNone(out["criterion_lrp"])
        self.assertEqual(out["criterion_lrp_status"], "censored")
        self.assertIsNone(out["wcs"])
        self.assertEqual(out["wcs_status"], "no_window")

    def test_impact_first_voids_lrp(self):
        seq = self._sequence(3.0, frames=3)
        out = TP.evaluate_sequence(seq, fps=10.0, t_react=0.7, epsilon=0.05,
                                   impact_frame=0)
        self.assertIsNone(out["criterion_lrp"])
        self.assertEqual(out["criterion_lrp_status"], "impact_first")
        self.assertIsNone(out["wcs"])
        self.assertIsNone(out["tai"])

    def test_execution_window_guard(self):
        seq = self._sequence(40.0)
        out = TP.evaluate_sequence(seq, fps=10.0, t_react=0.7, epsilon=0.05)
        ok = TP.assess_execution_window(out["series"], {"abstain": False, "p_unknown": 0.05},
                                        pu_max=0.25, resid_max=3.0)
        self.assertTrue(ok["valid"])
        bad = TP.assess_execution_window(out["series"],
                                         {"abstain": True, "p_unknown": 0.9,
                                          "resid": 10.0}, pu_max=0.25, resid_max=3.0)
        self.assertFalse(bad["valid"])
        self.assertTrue(bad["recheck"])


class TestLRP(unittest.TestCase):
    def test_three_views_and_quantiles(self):
        prior = {"t_lrp_p10": 10.0, "t_lrp_p50": 12.0, "t_lrp_p90": 15.0,
                 "resid": 0.4, "abstain": False, "confidence": 0.8}
        gt = {"lrp": 14, "first_contact": 20}
        out = LRP.assemble(12, "ok", None, prior, gt)
        self.assertEqual(out["criterion_lrp"], 12)
        self.assertEqual(out["lrp_forecast"]["status"], "ok")
        self.assertEqual(out["lrp_forecast"]["execution"]["frame"], 10.0)
        self.assertEqual(out["lrp_forecast"]["execution"]["quantile"], "p10")
        self.assertEqual(out["gt_lrp"]["frame"], 14)
        self.assertTrue(LRP.check_quantiles(out["lrp_forecast"])["ok"])

    def test_bad_quantiles_flagged(self):
        prior = {"t_lrp_p10": 15.0, "t_lrp_p50": 12.0, "t_lrp_p90": 10.0,
                 "abstain": False}
        fc = LRP._as_forecast(prior)
        self.assertEqual(fc["status"], "inconsistent_quantiles")
        self.assertFalse(LRP.check_quantiles(fc)["ok"])

    def test_abstain_and_censored(self):
        fc = LRP._as_forecast({"abstain": True, "reason": "n<3"})
        self.assertEqual(fc["status"], "abstain")
        self.assertIsNone(fc["p50"])
        g = LRP._as_gt({"lrp": None, "first_contact": None})
        self.assertEqual(g["status"], "censored")
        g2 = LRP._as_gt(None)
        self.assertEqual(g2["status"], "unavailable")


class TestResidual(unittest.TestCase):
    def _risk(self, p, dv=None, n=0):
        a = Action("ue-brake", "brake", a_long=7.0, y_lat=0.0)
        r = ActionRisk(action=a, p_hit=p, known_hit=p, unknown_risk=0.0)
        r.collision_dv_mean = dv
        r.n_collisions = n
        return r

    def test_zero_when_no_hit(self):
        out = RES.residual_risk(self._risk(0.0), masses=(1500, 1500))
        self.assertEqual(out["status"], "zero_no_risk")
        self.assertEqual(out["R"], 0.0)

    def test_unavailable_without_collision_samples(self):
        out = RES.residual_risk(self._risk(0.3, dv=None, n=0))
        self.assertEqual(out["status"], "unavailable")
        self.assertIsNone(out["R"])
        self.assertIn("no_collision_samples", out["reason"])

    def test_formula_and_upper_bound_label(self):
        out = RES.residual_risk(self._risk(0.4, dv=10.0, n=3), masses=(1500, 1500),
                                geometry="front")
        self.assertEqual(out["status"], "ok")
        self.assertAlmostEqual(out["R"], out["alpha"]["value"] * 0.4 * out["severity_mean"],
                               places=6)
        self.assertEqual(out["bound_kind"], "conservative_upper_bound")
        self.assertIn("不是 MPC 实际轨迹风险", out["note"])

    def test_tail_counts_into_R_by_max(self):
        base = RES.residual_risk(self._risk(0.2, dv=10.0, n=3), masses=(1500, 1500))
        tail = RES.residual_risk(self._risk(0.2, dv=10.0, n=3), masses=(1500, 1500),
                                 tail_p=0.35)
        self.assertAlmostEqual(base["p_used"], 0.2, places=6)
        self.assertAlmostEqual(tail["p_used"], 0.35, places=6)
        self.assertTrue(tail["tail_applied"])
        self.assertGreater(tail["R"], base["R"])
        self.assertAlmostEqual(tail["R"],
                               tail["alpha"]["value"] * 0.35 * tail["severity_mean"],
                               places=6)

    def test_tail_below_p_hit_does_not_change_R(self):
        base = RES.residual_risk(self._risk(0.4, dv=10.0, n=3), masses=(1500, 1500))
        low = RES.residual_risk(self._risk(0.4, dv=10.0, n=3), masses=(1500, 1500),
                                tail_p=0.1)
        self.assertFalse(low["tail_applied"])
        self.assertAlmostEqual(low["R"], base["R"], places=6)


class TestSerialize(unittest.TestCase):
    def test_nan_inf_become_null_with_reason(self):
        payload = {"ok": 1.0, "nan": math.nan, "inf": math.inf,
                   "nested": [1.0, math.nan]}
        s = SER.serialize(payload, default_reason="unavailable_in_window")
        self.assertIsNone(s["data"]["nan"])
        self.assertIsNone(s["data"]["inf"])
        self.assertEqual(len(s["nulls"]), 3)
        self.assertTrue(all(n["reason"] == "unavailable_in_window" for n in s["nulls"]))
        json.dumps(s, allow_nan=False)      # 必须能严格序列化
        self.assertEqual(s["data"]["ok"], 1.0)


if __name__ == "__main__":
    unittest.main()

class TestTemporalMaxField(unittest.TestCase):
    def test_M_takes_last_avoidable_frame(self):
        base = {"grid": {"x0": 0.0, "z0": 0.0, "res": 1.0, "nx": 2, "nz": 2},
                "coordinate_frame": "world_xz"}
        f1 = dict(base, frame=10, omega_e=[[True, True], [True, False]])
        f2 = dict(base, frame=20, omega_e=[[True, False], [False, False]])
        out = SP.temporal_max_grid([f1, f2], epsilon=0.05)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["M"], [[20, 10], [10, None]])
        self.assertTrue(out["valid"])

    def test_align_different_grids(self):
        base = {"grid": {"x0": 0.0, "z0": 0.0, "res": 1.0, "nx": 2, "nz": 2}}
        f1 = dict(base, frame=10, omega_e=[[True, True], [True, False]])
        f2 = {"frame": 20, "grid": {"x0": 1.0, "z0": 0.0, "res": 1.0, "nx": 2, "nz": 2},
              "omega_e": [[True, False], [False, False]]}
        out = SP.temporal_max_grid([f1, f2], epsilon=0.05, align=True)
        self.assertEqual(out["status"], "ok")
        self.assertTrue(out["valid"])
        self.assertTrue(out["aligned"])

    def test_grid_mismatch_rejected(self):
        a = {"frame": 1, "grid": {"x0": 0, "z0": 0, "res": 1, "nx": 2, "nz": 2},
             "omega_e": [[True, False], [False, False]]}
        b = {"frame": 2, "grid": {"x0": 1, "z0": 0, "res": 1, "nx": 2, "nz": 2},
             "omega_e": [[True, False], [False, False]]}
        out = SP.temporal_max_grid([a, b])
        self.assertEqual(out["status"], "unavailable")
        self.assertIn("grid_mismatch", out["reason"])


class TestResidualED(unittest.TestCase):
    def test_dv_severity_subtracts_lateral(self):
        a = Action("ue-brake", "brake", a_long=7.0, y_lat=0.0)
        r = ActionRisk(action=a, p_hit=0.5, known_hit=0.5, unknown_risk=0.0)
        r.collision_dv_mean, r.collision_dv_lat_mean, r.n_collisions = 10.0, 4.0, 5
        out = RES.residual_risk(r, masses=(1500, 1500))
        self.assertAlmostEqual(out["delta_v_severity_mps"], 6.0, places=4)
        self.assertGreater(out["E_d_J"], 0.0)
        self.assertAlmostEqual(out["R"], out["alpha"]["value"] * 0.5 * out["severity_mean"],
                               places=5)
