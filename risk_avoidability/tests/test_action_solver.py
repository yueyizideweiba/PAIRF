# -*- coding: utf-8 -*-
"""Stage 3：动作条件求解器（固定 u 跨假设、质量守恒、相态阈值、兼容）。"""
from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.solver import action_conditioned_solver as ACS  # noqa: E402
from experiments.solver import compat as CP  # noqa: E402
from experiments.solver.actions import build_actionset  # noqa: E402
from experiments.solver.primitives import rollout  # noqa: E402
from experiments.solver.types import Action, TrajectoryHypothesis  # noqa: E402
from experiments.scene_contract import (MapData, OcclusionSpec, OnlineContext,  # noqa: E402
                                        TrackState)

DT = 0.1
HORIZON = 3.0
N = int(round(HORIZON / DT))


def _state(tid, x, z, vx, vz, dims=(2.0, 1.6, 4.5), cls="vehicle", yaw=None):
    return TrackState(track_id=tid, frame=0, timestamp=0.0, position=(x, z),
                      velocity=(vx, vz), acceleration=(0.0, 0.0),
                      yaw=(math.atan2(vx, vz) if yaw is None else yaw),
                      dimensions=dims, cls=cls)


def _ctx(ego, others):
    tracks = {0: {0: ego}}
    for tid, st in others.items():
        tracks[tid] = {0: st}
    return OnlineContext(dataset="synthetic", recording_id=1, fps=1.0 / DT, ego_id=0,
                         frame=0, history_frames=(0,), tracks=tracks,
                         track_ids=tuple(sorted(tracks)), map=MapData(),
                         occlusion=OcclusionSpec(), provenance={"test": True})


def _batch(agent_id, paths, probs, p_u, dims=(2.0, 1.6, 4.5), cls="vehicle",
           sigma_m=0.3):
    """paths: 每条模态的 [(x,z)...]（长度 N）。"""
    from experiments.prediction.predictor import PredictionBatch, TrajectoryMode
    modes = [TrajectoryMode(mode_id=i, xy=[list(p) for p in path], prob=float(p),
                            sigma_m=float(sigma_m), source="test")
             for i, (path, p) in enumerate(zip(paths, probs))]
    b = PredictionBatch(model_type="test_multimodal", checkpoint_id="unit",
                        calibration_id=None, dataset="synthetic", recording_id=1,
                        ego_id=int(agent_id), frame=0, horizon_s=HORIZON, dt=DT,
                        k=len(modes),
                        coordinate_transform={"origin": [0.0, 0.0], "yaw": 0.0,
                                              "scale_m": 1.0, "frame": "world_xz"},
                        modes=modes, p_unknown=float(p_u))
    b.check()
    return b


def _straight(x, v, z0=0.0, vz=None):
    return [[x, z0 + (v if vz is None else vz) * (i + 1) * DT] for i in range(N)]


def _static(x, z):
    return [[x, z] for _ in range(N)]


class TestActionSet(unittest.TestCase):
    def test_uc_subset_ue_and_friction(self):
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        # 放在 40 m 之外，留出横向动作时间（12 m 处连反应时间都不够，不该有转向动作）
        hyps = [TrajectoryHypothesis("m0", "mode", _static(0.0, 45.0), 1.0, 1)]
        params = {"mu": 0.8, "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75,
                  "a_comfort_mps2": 3.0, "a_lat_comfort_mps2": 3.0, "t_react": 0.7}
        aset = build_actionset(ego, hyps, params, HORIZON, DT)
        self.assertTrue(aset.check_subset())
        self.assertGreater(len(aset.ue), len(aset.uc))
        kinds = {a.kind for a in aset.ue}
        self.assertTrue({"brake", "steer_left", "steer_right"} <= kinds)
        self.assertIsNotNone(aset.u0)



    def test_lateral_gate_uses_figure_formula(self):
        # 图口径：T=W/v，a_lat^cand=2W/T²=2v²/W
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        hyps = [TrajectoryHypothesis("m0", "mode", _static(0.0, 45.0), 1.0, 1)]
        params = {"mu": 0.5, "cap_brake_mps2": 4.9, "cap_lat_mps2": 4.9,
                  "a_comfort_mps2": 3.0, "a_lat_comfort_mps2": 3.0, "t_react": 0.7}
        aset = build_actionset(ego, hyps, params, HORIZON, DT)
        steer = [a for a in aset.ue if a.kind.startswith("steer")]
        self.assertTrue(steer)
        a = steer[0]
        self.assertIsNotNone(a.lateral_required_accel)
        expect = 2.0 * 12.0 ** 2 / abs(a.y_lat)
        self.assertAlmostEqual(a.lateral_required_accel, expect, places=4)
        self.assertEqual(a.lateral_feasible_by_clearance,
                         bool(a.lateral_required_accel <= 4.9 + 1e-9))


class TestCounterexample(unittest.TestCase):
    """旧语义：两个模态各自有解 → 成功质量相加 = 1；新语义：不存在同一动作同时躲开两者。

    几何：ego 12 m/s、μ=0.5；世界 A 障碍在 (+1.0, 22)，世界 B 障碍在 (-1.0, 22)。
    制动刹不住（停止距离 ≈23 m > 22 m）；向左只能躲 B、向右只能躲 A。
    """

    PARAMS = {"mu": 0.5, "cap_brake_mps2": 4.9, "cap_lat_mps2": 4.9,
              "a_comfort_mps2": 3.0, "a_lat_comfort_mps2": 3.0, "t_react": 0.7,
              "jerk_mps3": 20.0}

    def _solve_one(self, x, estimator="mc"):
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        ctx = _ctx(ego, {1: _state(1, x, 22.0, 0.0, 0.0)})
        batch = _batch(1, [_static(x, 22.0)], [1.0], 0.0)
        return ACS.solve(ctx, {1: batch}, self.PARAMS, horizon_s=HORIZON, dt=DT,
                         epsilon=0.05, samples_per_mode=1, min_samples=1,
                         estimator=estimator)

    def _solve_both(self, estimator="mc"):
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        ctx = _ctx(ego, {1: _state(1, 1.0, 22.0, 0.0, 0.0),
                         2: _state(2, -1.0, 22.0, 0.0, 0.0)})
        # 把两个世界合成同一参与者的两个模态（p=0.5/0.5）
        batch = _batch(1, [_static(1.0, 22.0), _static(-1.0, 22.0)], [0.5, 0.5], 0.0)
        return ACS.solve(ctx, {1: batch}, self.PARAMS, horizon_s=HORIZON, dt=DT,
                         epsilon=0.05, samples_per_mode=1, min_samples=1,
                         estimator=estimator)

    def test_each_world_is_avoidable_alone(self):
        # MC（单条无噪样本）判"完全可避"；解析估计量按 σ=0.3 给出有限裕度，
        # 两者都必须明显可避。
        self.assertGreater(self._solve_one(1.0, "mc").a_e, 0.9)
        self.assertGreater(self._solve_one(-1.0, "mc").a_e, 0.9)
        self.assertGreater(self._solve_one(1.0, "analytic").a_e, 0.8)
        self.assertGreater(self._solve_one(-1.0, "analytic").a_e, 0.8)

    def test_no_single_action_avoids_both(self):
        res = self._solve_both("mc")
        res.check()
        self.assertGreater(res.p_hit0, 0.99)      # 直行两边都撞
        # 两个等概率世界各有一个"只能躲一个"的最优动作 ⇒ 最小命中质量 0.5
        self.assertAlmostEqual(res.a_e, 0.5, places=2)   # 没有任何单一动作能全躲
        # 旧"逐模态各选动作再相加"会把这个场景算成 1.0 可避
        self.assertLess(res.a_e, 0.9)

    def test_counterexample_holds_under_analytic_estimator(self):
        """估计量换成解析高斯积分后，反例的**语义**必须不变。

        不变量：两个等概率世界里，最优单一动作最多只能躲掉其中一个，
        所以 a_e(双模态) ≈ 0.5 × a_e(单世界)。MC 因为用单条无噪样本把
        a_e(单世界) 判成 1.0，掩盖了"裕度只有约 1σ"；解析值 0.84 更诚实，
        但比例关系一致。
        """
        single = self._solve_one(1.0, "analytic").a_e
        both = self._solve_both("analytic")
        both.check()
        self.assertGreater(both.p_hit0, 0.99)
        self.assertAlmostEqual(both.a_e, 0.5 * single, places=2)
        self.assertLess(both.a_e, 0.9)           # 旧加法语义会算成 1.0


class TestPhysicalDeltaV(unittest.TestCase):
    """接触时刻 Δv 必须来自均值轨迹，不能被蒙特卡洛逐帧噪声灌成假速度。"""

    PARAMS = {"mu": 0.5, "cap_brake_mps2": 4.9, "cap_lat_mps2": 4.9,
              "a_comfort_mps2": 3.0, "a_lat_comfort_mps2": 3.0, "t_react": 0.7,
              "jerk_mps3": 20.0}

    def test_delta_v_is_physical_under_large_sigma(self):
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 22.0, 0.0, 0.0)})
        batch = _batch(1, [_static(0.0, 22.0)], [1.0], 0.0, sigma_m=2.0)
        res = ACS.solve(ctx, {1: batch}, self.PARAMS, horizon_s=HORIZON, dt=DT,
                        epsilon=0.05, samples_per_mode=8, min_samples=1)
        dvs = [r.collision_dv_max for r in res.action_risks
               if r.collision_dv_max is not None]
        self.assertTrue(dvs, "该场景应至少有一个动作发生接触")
        self.assertLess(max(dvs), 40.0,
                        "样本逐帧差分不应出现在 Δv 里（旧实现可到 97 m/s）")

    def test_samples_are_time_correlated(self):
        h = TrajectoryHypothesis("m", "mode", [[i * 0.5, 0.0] for i in range(30)],
                                 1.0, 1, sigma_m=2.0)
        ss = h.as_samples(50, np.random.RandomState(0))
        d = np.abs(np.diff(np.asarray(ss, dtype=np.float64), axis=1))
        # 独立逐帧噪声的 |Δ| 均值 ≈ 2.26 m；一阶 Gauss-Markov 应明显更小
        self.assertLess(float(d.mean()), 1.6)


class TestFootprint2p5d(unittest.TestCase):
    """当前帧 2.5D footprint（地面多边形 + 高度区间），预测期仍走 OBB-SAT。"""

    def test_footprint_shape_and_source(self):
        from experiments.solver.primitives import footprint_2p5d
        a = _state(0, 0.0, 0.0, 0.0, 10.0)
        f = footprint_2p5d(a)
        self.assertEqual(len(f["poly"]), 4)
        self.assertEqual(f["source"], "dims_2p5d")
        self.assertEqual(f["z_range"], [0.0, 1.6])
        self.assertEqual(f["track_id"], 0)

    def test_contact_uses_footprint(self):
        from experiments.solver.primitives import contact_2p5d
        a = _state(0, 0.0, 0.0, 0.0, 10.0)
        near = _state(1, 0.0, 2.0, 0.0, 0.0)
        far = _state(2, 0.0, 40.0, 0.0, 0.0)
        self.assertTrue(contact_2p5d(a, near))
        self.assertFalse(contact_2p5d(a, far))

    def test_tall_vehicle_still_contact(self):
        from experiments.solver.primitives import contact_2p5d
        a = _state(0, 0.0, 0.0, 0.0, 10.0)
        truck = _state(1, 0.0, 2.0, 0.0, 0.0, dims=(2.5, 3.2, 8.0), cls="truck")
        self.assertTrue(contact_2p5d(a, truck))


class TestUnknownMass(unittest.TestCase):
    def _solved(self, p_u, unknown_policy="upper_bound"):
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        other = _state(1, 0.0, 25.0, 0.0, 0.0)
        ctx = _ctx(ego, {1: other})
        batch = _batch(1, [_static(0.0, 25.0)], [1.0 - p_u], p_u)
        params = {"mu": 0.8, "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75,
                  "a_comfort_mps2": 3.0, "a_lat_comfort_mps2": 3.0, "t_react": 0.7}
        return ACS.solve(ctx, {1: batch}, params, horizon_s=HORIZON, dt=DT,
                         epsilon=0.05, samples_per_mode=1, min_samples=1,
                         unknown_policy=unknown_policy)

    def test_no_unknown(self):
        r = self._solved(0.0)
        for risk in r.action_risks:
            self.assertAlmostEqual(risk.p_hit, risk.known_hit, places=6)
            self.assertAlmostEqual(risk.unknown_risk, 0.0, places=6)

    def test_reachability_policy_bounded_by_upper_bound(self):
        """reachability 口径必须 ≤ upper_bound 口径，且不得判 safe 为更危险。"""
        ub = self._solved(0.35, "upper_bound")
        rc = self._solved(0.35, "reachability")
        for a, b in zip(sorted(ub.action_risks, key=lambda x: x.action.action_id),
                        sorted(rc.action_risks, key=lambda x: x.action.action_id)):
            self.assertLessEqual(b.unknown_risk, a.unknown_risk + 1e-9)
            self.assertLessEqual(b.p_hit, a.p_hit + 1e-9)
        self.assertGreaterEqual(rc.a_e, ub.a_e - 1e-9)

    def test_reachability_unknown_still_bounded_by_p_u(self):
        """无论几何多不利，r_u 都不能超过 p_u —— 上界性质必须保持。"""
        for p_u in (0.1, 0.5, 0.9):
            r = self._solved(p_u, "reachability")
            for a in r.action_risks:
                self.assertLessEqual(a.unknown_risk, p_u + 1e-9)

    def test_partial_unknown_is_conservative(self):
        r0, r1 = self._solved(0.0), self._solved(0.35)
        for a0, a1 in zip(r0.action_risks, r1.action_risks):
            self.assertGreaterEqual(a1.p_hit, a0.p_hit - 1e-9)
            self.assertLessEqual(a1.unknown_risk, 0.35 + 1e-9)
        self.assertLessEqual(r1.a_c, r0.a_c + 1e-9)

    def test_all_unknown_cannot_be_safe(self):
        r = self._solved(1.0)
        self.assertNotEqual(r.phase, "safe")
        self.assertAlmostEqual(r.a_c, 0.0, places=6)
        self.assertAlmostEqual(r.a_e, 0.0, places=6)

    def test_display_does_not_change_numbers(self):
        r = self._solved(0.2)
        before = [x.p_hit for x in r.action_risks]
        d1 = r.to_dict()
        d2 = r.to_dict()
        self.assertEqual(d1["p_hit0"], d2["p_hit0"])
        self.assertEqual(before, [x.p_hit for x in r.action_risks])


class TestPhases(unittest.TestCase):
    def _solve(self, ego_v, other_xy, p_u=0.0, mu=0.8, t_react=0.7, dims=(2.0, 1.6, 4.5)):
        ego = _state(0, 0.0, 0.0, 0.0, ego_v)
        other = _state(1, other_xy[0][0], other_xy[0][1], 0.0, 0.0)
        ctx = _ctx(ego, {1: other})
        batch = _batch(1, [other_xy], [1.0], p_u, dims=dims)
        params = {"mu": mu, "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75,
                  "a_comfort_mps2": 3.0, "a_lat_comfort_mps2": 3.0,
                  "t_react": t_react, "jerk_mps3": 20.0}
        return ACS.solve(ctx, {1: batch}, params, horizon_s=HORIZON, dt=DT,
                         epsilon=0.05, samples_per_mode=1, min_samples=1)

    def test_safe(self):
        r = self._solve(12.0, _static(0.0, 100.0))
        self.assertEqual(r.phase, "safe")

    def test_warning(self):
        r = self._solve(12.0, _static(0.0, 40.0))
        self.assertEqual(r.phase, "warning")
        self.assertGreaterEqual(r.a_c, 0.95)

    def test_danger(self):
        # 对方是宽车（2.5 m）：舒适横向能力（2.16 m）不足以让出 2.45 m 净空，
        # 紧急制动仍能刹住 → danger
        r = self._solve(12.0, _static(0.0, 24.0), dims=(2.5, 3.2, 8.0))
        self.assertEqual(r.phase, "danger")
        self.assertLess(r.a_c, 0.95)
        self.assertGreaterEqual(r.a_e, 0.95)

    def test_occurrence(self):
        r = self._solve(12.0, _static(0.0, 6.0))
        self.assertEqual(r.phase, "occurrence")
        self.assertLess(r.a_e, 0.95)
        self.assertIn("紧急可避不可证", r.phase_reason)
        self.assertTrue(r.aeb)
        self.assertTrue(r.no_chance_feasible)

    def test_impact_priority(self):
        r = self._solve(12.0, _static(0.0, 2.0))
        self.assertEqual(r.phase, "impact")

    def test_epsilon_comparisons_are_consistent(self):
        for eps in (0.0, 0.05, 0.2):
            r = self._solve(12.0, _static(0.0, 40.0))
            r.epsilon = eps
            # 相态只由 p_hit0/A_c/A_e 与 ε 的关系决定（不依赖显示参数）
            if r.p_hit0 <= eps + 1e-12:
                self.assertEqual(r.phase, "safe")
            elif r.a_c >= 1.0 - eps:
                self.assertEqual(r.phase, "warning")

    def test_ac_le_ae(self):
        for z in (6.0, 26.0, 40.0):
            r = self._solve(12.0, _static(0.0, z))
            r.check()
            self.assertLessEqual(r.a_c, r.a_e + 1e-9)


class TestMonotonicity(unittest.TestCase):
    def _a_e(self, mu, t_react):
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        other = _state(1, 0.0, 30.0, 0.0, 0.0)
        ctx = _ctx(ego, {1: other})
        batch = _batch(1, [_static(0.0, 30.0)], [1.0], 0.0)
        params = {"mu": mu, "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75,
                  "a_comfort_mps2": 3.0, "a_lat_comfort_mps2": 3.0,
                  "t_react": t_react, "jerk_mps3": 20.0}
        return ACS.solve(ctx, {1: batch}, params, horizon_s=HORIZON, dt=DT,
                         epsilon=0.05, samples_per_mode=1, min_samples=1).a_e

    def test_lower_mu_or_slower_reaction_does_not_increase_avoidability(self):
        base = self._a_e(0.9, 0.5)
        low_mu = self._a_e(0.3, 0.5)
        slow = self._a_e(0.9, 1.2)
        self.assertLessEqual(low_mu, base + 1e-6)
        self.assertLessEqual(slow, base + 1e-6)


class TestCompatibility(unittest.TestCase):
    def test_legacy_fields_untouched_and_new_versioned(self):
        from tests.fixtures import scenarios as S
        c = S.by_name("comfort_brake")
        pa, va, aa, da, pb, vb, ab, db, cls = S.pair_args(c)
        out = CP.solve_pair_both(pa, va, aa, da, pb, vb, ab, db, cls,
                                 params={"mu": 0.8}, horizon_s=HORIZON, dt=DT)
        self.assertEqual(out["legacy"]["source"], "legacy_pairwise_v1")
        for k in ("p_hit0", "p_c", "p_e", "kappa"):
            self.assertIn(k, out["legacy"])
        self.assertIn("action_conditioned", out)
        self.assertEqual(out["action_conditioned"]["schema_version"],
                         "action-conditioned-solver/1.0.0")
        self.assertEqual(out["mapping"], "none_lossless_not_possible")

    def test_legacy_view_refuses_fake_mapping(self):
        from tests.fixtures import scenarios as S
        c = S.by_name("comfort_brake")
        pa, va, aa, da, pb, vb, ab, db, cls = S.pair_args(c)
        out = CP.solve_pair_both(pa, va, aa, da, pb, vb, ab, db, cls,
                                 params={"mu": 0.8}, horizon_s=HORIZON, dt=DT)
        ctx = CP.build_pair_context(pa, va, aa, da, pb, vb, ab, db, cls)
        batch = CP._degenerate_batch(ctx.tracks[2][0], HORIZON, DT)
        res = ACS.solve(ctx, {2: batch}, {"mu": 0.8}, horizon_s=HORIZON, dt=DT,
                        epsilon=0.05, samples_per_mode=1)
        view = CP.legacy_view(res)
        self.assertFalse(view["available"])
        self.assertIn("不存在无损映射", view["reason"])


class TestRobustness(unittest.TestCase):
    def test_no_batches_never_says_safe(self):
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 100.0, 0.0, 0.0)})
        r = ACS.solve(ctx, {}, {"mu": 0.8}, horizon_s=HORIZON, dt=DT)
        self.assertNotEqual(r.phase, "safe")
        self.assertIn("degraded_no_evidence", r.quality_flags)

    def test_no_nan_or_inf(self):
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 20.0, 0.0, 0.0)})
        r = ACS.solve(ctx, {1: _batch(1, [_static(0.0, 20.0)], [1.0], 0.0)},
                      {"mu": 0.8}, horizon_s=HORIZON, dt=DT, samples_per_mode=2,
                      min_samples=1)
        d = r.to_dict()
        text = str(d)
        self.assertNotIn("nan", text.lower())
        self.assertNotIn("inf", text.lower())


if __name__ == "__main__":
    unittest.main()

class TestStage0Fixtures(unittest.TestCase):
    """六类合成夹具在新求解器下的相态（与 Stage 0 记录一致）。"""

    EXPECT = {"no_conflict": "safe", "straight_approach": "safe",
              "comfort_brake": "warning", "emergency_only": "danger",
              "unavoidable": "occurrence", "already_contact": "impact"}

    def test_six_phases(self):
        from tests.fixtures import scenarios as S
        got = {}
        for c in S.cases():
            pa, va, aa, da, pb, vb, ab, db, cls = S.pair_args(c)
            out = CP.solve_pair_both(pa, va, aa, da, pb, vb, ab, db, cls,
                                     params={"mu": 0.8}, horizon_s=HORIZON, dt=DT)
            got[c["name"]] = out["action_conditioned"]["phase"]
        self.assertEqual(got, self.EXPECT)

    def test_phase_zones_entry_returns_versioned_result(self):
        import phase_zones as P
        from tests.fixtures import scenarios as S
        c = S.by_name("comfort_brake")
        pa, va, aa, da, pb, vb, ab, db, cls = S.pair_args(c)
        ctx = CP.build_pair_context(pa, va, aa, da, pb, vb, ab, db, cls)
        batch = CP._degenerate_batch(ctx.tracks[2][0], HORIZON, DT)
        out = P.analyze_pair_action_conditioned(ctx, {2: batch},
                                                {"mu": 0.8}, horizon_s=HORIZON,
                                                dt=DT, samples_per_mode=1,
                                                min_samples=1)
        self.assertEqual(out["schema_version"], "action-conditioned-solver/1.0.0")
        self.assertIn("action_conditioned", out)
        self.assertEqual(out["phase"], "warning")


class TestFixedSemantics(unittest.TestCase):
    """本轮修复：danger 不应误触发 AEB；多参与者未知质量不能被置 0。"""

    def test_danger_with_emergency_action_does_not_set_aeb(self):
        r = TestPhases()._solve(12.0, _static(0.0, 24.0), dims=(2.5, 3.2, 8.0))
        self.assertEqual(r.phase, "danger")
        self.assertFalse(r.aeb)
        self.assertFalse(r.no_chance_feasible)
        self.assertGreaterEqual(r.a_e, 0.95)

    def test_multi_participant_unknown_mass_is_kept(self):
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 8.0, 0.0, 0.0),
                         2: _state(2, 6.0, 40.0, 0.0, 0.0)})
        b1 = _batch(1, [_static(0.0, 8.0)], [1.0], 0.0)
        b2 = _batch(2, [_static(6.0, 40.0)], [0.7], 0.3)
        r = ACS.solve(ctx, {1: b1, 2: b2}, {"mu": 0.8}, horizon_s=3.0, dt=DT,
                      epsilon=0.05, samples_per_mode=1, min_samples=1,
                      unknown_policy="upper_bound")
        r.check()
        hit = [a for a in r.action_risks if a.p_hit >= 0.99]
        self.assertTrue(hit)
        for a in hit:
            self.assertAlmostEqual(a.unknown_mass, 0.3, places=6)
            self.assertAlmostEqual(a.known_hit + a.unknown_risk, a.p_hit, places=6)
        # reachability 下未知质量只按"仍会接触"的条件概率计入，必须 ≤ 上界口径
        r2 = ACS.solve(ctx, {1: b1, 2: b2}, {"mu": 0.8}, horizon_s=3.0, dt=DT,
                       epsilon=0.05, samples_per_mode=1, min_samples=1,
                       unknown_policy="reachability")
        r2.check()
        for a in r2.action_risks:
            self.assertLessEqual(a.unknown_mass, 0.3 + 1e-9)


class TestOBBGap(unittest.TestCase):
    def test_side_by_side_is_not_negative(self):
        from experiments.solver.primitives import obb_gap
        gap = obb_gap((0.0, 0.0), 0.0, (2.0, 1.6, 4.5),
                      (3.5, 0.0), 0.0, (2.0, 1.6, 4.5))
        self.assertAlmostEqual(gap, 1.5, places=6)


class TestGhostIntegration(unittest.TestCase):
    def test_ghost_enters_same_action_risk_without_double_count(self):
        import dataclasses
        from experiments.prediction import ghosts as GH
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 50.0, 0.0, 0.0)})
        spec = OcclusionSpec(status="explicit", geometry=[{
            "source_id": "occ1", "t_occluded_s": 3.0, "bearing_deg": 0.0,
            "distance_m": 15.0, "class": "vehicle", "n_hypotheses": 1}])
        ctx = dataclasses.replace(ctx, occlusion=spec)
        gs = GH.generate(ctx, spec, horizon_s=3.0, dt=0.1)
        self.assertTrue(gs.hypotheses)
        payload = gs.to_solver_form()
        payload["dt"] = 0.1
        b = _batch(1, [_static(0.0, 50.0)], [1.0], 0.0)
        without = ACS.solve(ctx, {1: b}, {"mu": 0.8}, horizon_s=3.0, dt=DT,
                            epsilon=0.05, samples_per_mode=1, min_samples=1)
        with_ghost = ACS.solve(ctx, {1: b}, {"mu": 0.8}, horizon_s=3.0, dt=DT,
                               epsilon=0.05, samples_per_mode=1, min_samples=1,
                               ghost_payload=payload)
        with_ghost.check()
        self.assertGreaterEqual(with_ghost.p_hit0, without.p_hit0 - 1e-9)
        self.assertGreaterEqual(with_ghost.diagnostics["ghosts"], 1)
        self.assertEqual(with_ghost.per_participant.get(-1000, 0.0) >= 0.0, True)


class TestUnknownAggregation(unittest.TestCase):
    """场景级未知质量不能随参与者数量连乘膨胀。"""

    PARAMS = {"mu": 0.8, "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75,
              "a_comfort_mps2": 3.0, "a_lat_comfort_mps2": 3.0, "t_react": 0.7,
              "jerk_mps3": 20.0}

    def _solve(self, agg, unknown_policy="upper_bound"):
        # 固定 upper_bound：本类锁的是**场景聚合公式**（max vs independent），
        # 与 r_u 的条件概率口径无关，混在一起会测不出聚合本身。
        ego = _state(0, 0.0, 0.0, 0.0, 10.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 50.0, 0.0, 0.0),
                         2: _state(2, 3.5, 50.0, 0.0, 0.0)})
        batches = {1: _batch(1, [_static(0.0, 50.0)], [0.9], 0.1),
                   2: _batch(2, [_static(3.5, 50.0)], [0.9], 0.1)}
        return ACS.solve(ctx, batches, self.PARAMS, horizon_s=HORIZON, dt=DT,
                         epsilon=0.05, samples_per_mode=2, min_samples=1,
                         unknown_aggregation=agg, unknown_policy=unknown_policy)

    def test_max_keeps_single_participant_bound(self):
        r = self._solve("max")
        self.assertAlmostEqual(r.p_hit0, 0.1, places=6)     # 只取最坏 p_u
        self.assertEqual(r.unknown_aggregation, "max")
        self.assertIn("unknown_mass_above_epsilon", r.quality_flags)

    def test_independent_inflates_with_participants(self):
        # 这两条锁的是**场景聚合公式**，与 r_u 口径无关，固定用 upper_bound
        r = self._solve("independent")
        self.assertAlmostEqual(r.p_hit0, 1 - 0.9 * 0.9, places=6)   # 0.19
        self.assertEqual(r.unknown_aggregation, "independent")

    def test_known_collision_unaffected_by_aggregation(self):
        # 已知命中在两种聚合下都应保留（不相乘/相加的只是未知分支）
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 22.0, 0.0, 0.0)})
        b = _batch(1, [_static(0.0, 22.0)], [0.9], 0.1)
        a = ACS.solve(ctx, {1: b}, self.PARAMS, horizon_s=HORIZON, dt=DT,
                      epsilon=0.05, samples_per_mode=3, min_samples=1,
                      unknown_aggregation="max")
        self.assertGreater(a.p_hit0, 0.5)


class TestSafePhaseRecommendsNoIntervention(unittest.TestCase):
    """safe 的定义是 p_hit0 ≤ ε（无干预即可接受），建议动作必须是 u0。

    回归锁：旧实现在 safe 时取 best_uc（U_c 里风险最低者），于是全程 safe 的
    inD 切片也会输出"右转/制动"建议；闭环把它真的执行下去，自车被推向邻车，
    control.phase 反而从 safe 升到 danger（实测 f47-51）。
    """

    PARAMS = {"mu": 0.8, "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75,
              "a_comfort_mps2": 3.0, "a_lat_comfort_mps2": 3.0, "t_react": 0.7,
              "jerk_mps3": 20.0}

    def _far_scene(self):
        ego = _state(0, 0.0, 0.0, 0.0, 10.0)
        # 对向车在 80 m 外横向错开，3 s 内不可能接触
        ctx = _ctx(ego, {1: _state(1, 20.0, 80.0, 0.0, 0.0)})
        batch = _batch(1, [_static(20.0, 80.0)], [1.0], 0.0)
        return ctx, batch

    def test_safe_phase_action_is_u0(self):
        ctx, batch = self._far_scene()
        res = ACS.solve(ctx, {1: batch}, self.PARAMS, horizon_s=HORIZON, dt=DT,
                        epsilon=0.05, samples_per_mode=4, min_samples=1)
        self.assertEqual(res.phase, "safe")
        d = res.to_dict()
        self.assertEqual(d["action"]["source"], "u0")
        self.assertEqual(d["action"]["kind"], "keep")
        self.assertAlmostEqual(d["action"]["params"]["a_long"], 0.0, places=9)
        self.assertAlmostEqual(d["action"]["params"]["y_lat"], 0.0, places=9)

    def test_non_safe_phase_still_recommends_an_intervention(self):
        """危险场景仍必须给出干预动作，不能因为上面的改动变成"永远不动"。"""
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 14.0, 0.0, 0.0)})
        batch = _batch(1, [_static(0.0, 14.0)], [1.0], 0.0)
        res = ACS.solve(ctx, {1: batch}, self.PARAMS, horizon_s=HORIZON, dt=DT,
                        epsilon=0.05, samples_per_mode=4, min_samples=1)
        self.assertNotEqual(res.phase, "safe")
        d = res.to_dict()
        self.assertIsNotNone(d["action"])
        self.assertNotEqual(d["action"]["kind"], "keep")
