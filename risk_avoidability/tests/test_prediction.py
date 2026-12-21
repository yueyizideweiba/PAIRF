# -*- coding: utf-8 -*-
"""Stage 2：多模态预测链路（图/模型/契约/守恒/校准/幽灵/基线）。"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.prediction import calibration as CAL  # noqa: E402
from experiments.prediction import ghosts as GH  # noqa: E402
from experiments.prediction import metrics as MT  # noqa: E402
from experiments.prediction import training_data as TD  # noqa: E402
from experiments.prediction.baselines import predict_baseline  # noqa: E402
from experiments.prediction.graph_builder import (GraphError, build_context_graph,  # noqa: E402
                                                   build_graph)
from experiments.occlusion_geometry import blocked_duration_s, infer_occlusion  # noqa: E402
from experiments.prediction.model import ModelSpec, build_model  # noqa: E402
from experiments.prediction.sanity import PredictionSanityError, check_batch  # noqa: E402
from experiments.outputs import physical_lrp as PL  # noqa: E402
from experiments.prediction.predictor import (ModelUnavailable, PredictionError,  # noqa: E402
                                               PredictionBatch, Predictor, TrajectoryMode,
                                               _anisotropic_cov, assemble_batch,
                                               load_checkpoint, save_checkpoint)
from experiments.scene_contract import (MapData, OcclusionSpec, OnlineContext,  # noqa: E402
                                        TrackState)


def make_ctx(frame: int = 9, n_hist: int = 10, fps: float = 10.0,
             with_future: bool = False):
    tracks = {}
    ids = (1, 2)
    for ti, tid in enumerate(ids):
        tracks[tid] = {}
        for f in range(frame - n_hist + 1, frame + 1):
            z = (2.0 + 0.5 * ti) * f / fps
            x = 0.0 if tid == 1 else 3.5
            tracks[tid][f] = TrackState(track_id=tid, frame=f, timestamp=f / fps,
                                        position=(x, z), velocity=(0.0, 2.0 + 0.5 * ti),
                                        acceleration=(0.0, 0.0), yaw=0.0,
                                        dimensions=(2.0, 1.6, 4.5), cls="car")
    ctx = OnlineContext(dataset="synthetic", recording_id=1, fps=fps, ego_id=1,
                        frame=frame, history_frames=tuple(sorted(
                            {f for tr in tracks.values() for f in tr})),
                        tracks=tracks, track_ids=ids, map=MapData(),
                        occlusion=OcclusionSpec(), provenance={"test": True})
    if with_future:
        ctx.future_ground_truth = {1: {frame + 1: tracks[1][frame]}}
    return ctx


class TestCovariance(unittest.TestCase):
    def test_anisotropic_along_heading(self):
        cov = _anisotropic_cov([[0.0, 0.0], [10.0, 0.0]], 2.0, lateral_ratio=0.5)
        self.assertAlmostEqual(cov[0][0], 4.0, places=6)
        self.assertAlmostEqual(cov[1][1], 1.0, places=6)
        self.assertAlmostEqual(cov[0][1], 0.0, places=6)

    def test_rotated_covariance_has_offdiag(self):
        cov = _anisotropic_cov([[0.0, 0.0], [5.0, 5.0]], 2.0, lateral_ratio=0.5)
        self.assertNotEqual(round(cov[0][1], 6), 0.0)


class TestGeometricOcclusion(unittest.TestCase):
    def test_lane_cell_blocked_by_obb(self):
        ctx = make_ctx()
        ctx.map = MapData(status="available", lanes=[
            {"lane_id": "L", "centerline": [[3.5, 2.2], [12.0, 9.0]]}])
        occ = infer_occlusion(ctx, max_range_m=30.0)
        # make_ctx 的 agent 2 在 x=3.5、当前帧附近，应挡住 ego→lane 远端
        self.assertEqual(occ.status, "explicit")
        self.assertTrue(occ.geometry)
        self.assertEqual(occ.geometry[0]["class"], "vehicle")
        self.assertEqual(occ.geometry[0]["occluder_id"], 2)


class TestOcclusionDuration(unittest.TestCase):
    """几何幽灵的质量必须来自"连续被挡了多久"，不能因为 t_occ=0 恒为 0。"""

    def _ctx(self):
        tracks = {1: {}, 2: {}}
        for f in range(0, 11):
            tracks[1][f] = TrackState(track_id=1, frame=f, timestamp=f / 10.0,
                                      position=(0.0, 0.25 * f), velocity=(0.0, 2.5),
                                      acceleration=(0.0, 0.0), yaw=0.0,
                                      dimensions=(2.0, 1.6, 4.5), cls="car")
            tracks[2][f] = TrackState(track_id=2, frame=f, timestamp=f / 10.0,
                                      position=(3.5, 5.0), velocity=(0.0, 0.0),
                                      acceleration=(0.0, 0.0), yaw=0.0,
                                      dimensions=(2.0, 1.6, 4.5), cls="car")
        return OnlineContext(dataset="synthetic", recording_id=1, fps=10.0, ego_id=1,
                             frame=10, history_frames=tuple(range(0, 11)),
                             tracks=tracks, track_ids=(1, 2), map=MapData(),
                             occlusion=OcclusionSpec(), provenance={"test": True})

    def test_consecutive_blocked_frames_count(self):
        ctx = self._ctx()
        others = {f: [(2, ctx.tracks[2][f])] for f in range(0, 11)}
        d = blocked_duration_s(ctx, (7.0, 10.0), others)
        self.assertAlmostEqual(d, 1.1, places=6)

    def test_unblocked_cell_has_zero_duration(self):
        ctx = self._ctx()
        ctx.tracks[2] = {f: TrackState(track_id=2, frame=f, timestamp=f / 10.0,
                                       position=(-8.0, 5.0), velocity=(0.0, 0.0),
                                       acceleration=(0.0, 0.0), yaw=0.0,
                                       dimensions=(2.0, 1.6, 4.5), cls="car")
                         for f in range(0, 11)}
        others = {f: [(2, ctx.tracks[2][f])] for f in range(0, 11)}
        self.assertEqual(blocked_duration_s(ctx, (7.0, 10.0), others), 0.0)

    def test_positive_duration_gives_nonzero_ghost_mass(self):
        ctx = make_ctx()
        spec = OcclusionSpec(status="explicit",
                             geometry=[{"occluder_id": 3, "t_occluded_s": 1.0,
                                        "n_hypotheses": 1}])
        gs = GH.generate(ctx, spec, horizon_s=3.0, dt=0.1)
        self.assertGreater(gs.total_mass, 0.0)
        self.assertGreater(gs.p_merge, 0.0)

    def test_scaled_to_conserves_budget_as_residual(self):
        ctx = make_ctx()
        spec = OcclusionSpec(status="explicit",
                             geometry=[{"occluder_id": 3, "t_occluded_s": 0.5,
                                        "n_hypotheses": 1}])
        gs = GH.generate(ctx, spec, horizon_s=3.0, dt=0.1)
        s = gs.scaled_to(0.9)
        self.assertAlmostEqual(s.total_mass + s.residual_unknown, 0.9, places=6)
        self.assertAlmostEqual(s.residual_unknown, 0.9 - gs.total_mass, places=6)


class TestContextGraph(unittest.TestCase):
    def test_lane_and_occluder_context(self):
        ctx = make_ctx()
        ctx.map = MapData(status="available", lanes=[
            {"lane_id": "L1", "centerline": [[0.0, 0.0], [0.0, 1.0]]}])
        ctx.tracks[1][ctx.frame].lane_id = "L1"
        ctx.occlusion = OcclusionSpec(first_visible={2: ctx.frame + 1})
        g = build_context_graph(ctx)
        self.assertTrue(g["lanes_available"])
        self.assertIn("lane:L1", g["nodes"])
        self.assertTrue(any(e["type"] == "in_lane" for e in g["edges"]))
        self.assertTrue(any(e["type"] == "occludes" for e in g["edges"]))
        self.assertIn("lane_prior", g["nodes"]["1"])
        self.assertIn("nearest_lane", g["nodes"]["1"])

    def test_lane_successor_topology(self):
        ctx = make_ctx()
        ctx.map = MapData(status="available", lanes=[
            {"lane_id": "A", "centerline": [[0.0, 0.0], [0.0, 10.0]]},
            {"lane_id": "B", "centerline": [[0.0, 10.2], [0.0, 20.0]]}])
        g = build_context_graph(ctx)
        self.assertTrue(any(e["type"] == "lane_successor" for e in g["edges"]))

    def test_context_nodes_in_gnn_tensor(self):
        ctx = make_ctx()
        ctx.map = MapData(status="available", lanes=[
            {"lane_id": "L1", "centerline": [[0.0, 0.0], [0.0, 10.0]]}])
        g = build_graph(ctx, include_context=True, max_context_nodes=4)
        self.assertEqual(g.node_feat.shape[-1], 20)
        self.assertGreater(g.node_feat.shape[1], len(ctx.track_ids))
        self.assertTrue(any(int(t) < 0 for t in g.track_ids))
        self.assertEqual(g.meta["node_dim"], 20)

    def test_missing_map_is_explicit(self):
        g = build_context_graph(make_ctx())
        self.assertFalse(g["lanes_available"])
        self.assertIn("map_lane_geometry_unavailable", g["missing"])


class TestGraph(unittest.TestCase):
    def test_shapes_mask_and_no_nan(self):
        g = build_graph(make_ctx(), max_nodes=16, max_hist=10)
        self.assertEqual(g.node_feat.shape[1], 2)
        self.assertEqual(g.node_feat.shape[0], 10)
        self.assertTrue(g.node_mask.all())
        self.assertTrue(np.all(np.isfinite(g.node_feat)))
        self.assertTrue(np.all(np.isfinite(g.edge_feat)))
        self.assertEqual(g.ego_index, 0)
        self.assertEqual(g.track_ids, (1, 2))

    def test_normalizer_roundtrip(self):
        g = build_graph(make_ctx())
        world = np.array([[12.0, -7.0], [0.0, 0.0]])
        back = g.normalizer.from_local(g.normalizer.to_local(world))
        np.testing.assert_allclose(back, world, atol=1e-9)

    def test_missing_frame_is_masked_not_zeroed(self):
        ctx = make_ctx()
        f_mid = ctx.frame - 3
        del ctx.tracks[2][f_mid]
        g = build_graph(ctx)
        i = g.track_ids.index(2)
        ti = g.frames.index(f_mid)
        self.assertFalse(g.node_mask[ti, i])
        self.assertEqual(float(np.abs(g.node_feat[ti, i]).sum()), 0.0)

    def test_future_context_rejected(self):
        with self.assertRaises(GraphError):
            build_graph(make_ctx(with_future=True))


class TestModelAndContract(unittest.TestCase):
    def _ckpt(self, td: str, k: int = 6, tf: int = 30) -> str:
        import torch
        torch.manual_seed(0)
        model = build_model(ModelSpec(k_modes=k, future_len=tf))
        return save_checkpoint(os.path.join(td, "m.pt"), model, {"kind": "unit-test"})

    def test_forward_modes_are_distinct(self):
        import torch
        g = build_graph(make_ctx())
        model = build_model(ModelSpec(k_modes=6, future_len=30))
        ctx = make_ctx()
        # 直接走 predictor 的组装路径更接近实际
        path = self._ckpt(tempfile.mkdtemp())
        pr = Predictor(checkpoint_path=path, horizon_s=3.0, dt=0.1)
        batch = pr.predict(ctx)
        self.assertEqual(batch.k, 6)
        self.assertEqual(len(batch.modes[0].xy), 30)
        # K 条轨迹不能完全相同
        arrs = [np.asarray(m.xy) for m in batch.modes]
        for i in range(len(arrs)):
            for j in range(i + 1, len(arrs)):
                self.assertGreater(float(np.abs(arrs[i] - arrs[j]).max()), 1e-4)
        batch.check()

    def test_no_checkpoint_refuses(self):
        with self.assertRaises(ModelUnavailable):
            Predictor(checkpoint_path=None)

    def test_checkpoint_roundtrip_is_deterministic(self):
        td = tempfile.mkdtemp()
        path = self._ckpt(td)
        ctx = make_ctx()
        a = Predictor(checkpoint_path=path).predict(ctx).to_dict()
        b = Predictor(checkpoint_path=path).predict(ctx).to_dict()
        self.assertEqual(a["modes"], b["modes"])
        self.assertEqual(a["p_unknown"], b["p_unknown"])

    def test_wrong_checkpoint_version_fails(self):
        import torch
        td = tempfile.mkdtemp()
        p = os.path.join(td, "bad.pt")
        torch.save({"format": "avf-multimodal/9.9.9", "model_type": "gnn_multimodal",
                    "signature": {"type": "gnn_multimodal"}, "state_dict": {}}, p)
        with self.assertRaises(PredictionError) as ctx:
            load_checkpoint(p)
        self.assertIn("checkpoint_version_mismatch", str(ctx.exception))

    def test_sentinel_predict_rejects_future(self):
        path = self._ckpt(tempfile.mkdtemp())
        pr = Predictor(checkpoint_path=path)
        with self.assertRaises(GraphError):
            pr.predict(make_ctx(with_future=True))


class TestMassConservation(unittest.TestCase):
    def _batch(self, logits, min_prob=0.02):
        ctx = make_ctx()
        g = build_graph(ctx)
        traj = np.zeros((len(logits) - 1, 30, 2), dtype=np.float64)
        for k in range(traj.shape[0]):
            traj[k, :, 1] = np.linspace(0.1, 1.0 + 0.1 * k, 30)
        sig = np.zeros(len(logits) - 1)
        return assemble_batch(ctx, g.normalizer, traj, np.asarray(logits, float), sig,
                              model_type="gnn_multimodal", checkpoint_id="unit",
                              calibration=None, min_mode_prob=min_prob,
                              horizon_s=3.0, dt=0.1)

    def test_mass_sums_to_one(self):
        b = self._batch([2.0, 1.0, 0.5, 0.0, -1.0, 1.5, -0.5])
        m = b.check()
        self.assertAlmostEqual(m["total"], 1.0, places=9)

    def test_truncation_moves_mass_to_unknown(self):
        # 最后一个已知模态概率极低 → 被截断
        b = self._batch([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, -8.0], min_prob=0.1)
        self.assertGreater(b.truncated_mass, 0.0)
        self.assertAlmostEqual(b.known_mass() + b.p_unknown, 1.0, places=9)
        self.assertAlmostEqual(b.p_unknown, 1.0 - b.known_mass(), places=9)

    def test_corrupted_mass_is_rejected(self):
        b = self._batch([2.0, 1.0, 0.5, 0.0, -1.0, 1.5, -0.5])
        b.p_unknown = 0.99
        with self.assertRaises(PredictionError):
            b.check()

    def test_all_modes_truncated_becomes_all_unknown(self):
        b = self._batch([-8.0, -8.0, -8.0, -8.0, -8.0, -8.0, 6.0], min_prob=0.5)
        self.assertEqual(b.k, 0)
        self.assertAlmostEqual(b.p_unknown, 1.0, places=9)
        self.assertAlmostEqual(b.check()["total"], 1.0, places=9)


class TestBaselines(unittest.TestCase):
    def test_cv_and_ca_are_labeled(self):
        ctx = make_ctx()
        for name in ("cv_baseline", "ca_baseline"):
            b = predict_baseline(ctx, model_type=name, horizon_s=3.0, dt=0.1)
            d = b.to_dict()
            self.assertEqual(d["model_type"], name)
            self.assertIsNone(d["checkpoint_id"])
            self.assertIn("baseline", " ".join(d["warnings"]))
            self.assertEqual(len(d["modes"]), 1)


class TestGhosts(unittest.TestCase):
    def test_same_source_counted_once(self):
        ctx = make_ctx()
        spec = OcclusionSpec(status="explicit",
                             geometry=[{"occluder_id": 7, "bearing_deg": 5.0,
                                        "distance_m": 18.0, "n_hypotheses": 3,
                                        "t_occluded_s": 1.0}])
        gs = GH.generate(ctx, spec, horizon_s=3.0, dt=0.1)
        self.assertEqual(len(gs.hypotheses), 3)
        self.assertEqual(len(gs.source_mass), 1)              # 来源只计一次
        self.assertAlmostEqual(sum(h.prob for h in gs.hypotheses), gs.total_mass, places=9)
        self.assertFalse(any(h.calibrated for h in gs.hypotheses))

    def test_scaled_to_unknown_budget(self):
        ctx = make_ctx()
        spec = OcclusionSpec(status="explicit",
                             geometry=[{"occluder_id": 1, "bearing_deg": 0.0,
                                        "distance_m": 15.0, "n_hypotheses": 2,
                                        "t_occluded_s": 5.0}])
        gs = GH.generate(ctx, spec)
        self.assertGreater(gs.total_mass, 0.0)
        sc = gs.scaled_to(0.05)
        self.assertLessEqual(sc.total_mass, 0.05 + 1e-12)
        self.assertAlmostEqual(sc.residual_unknown, 0.0, places=9)
        sc.check(p_unknown=0.05)

    def test_ghost_budget_exceeds_pu_is_rejected(self):
        ctx = make_ctx()
        spec = OcclusionSpec(status="explicit",
                             geometry=[{"occluder_id": 1, "t_occluded_s": 5.0}])
        gs = GH.generate(ctx, spec)
        with self.assertRaises(GH.GhostError):
            gs.check(p_unknown=0.0001)


    def test_lane_class_prior_and_merge_threshold(self):
        ctx = make_ctx()
        spec = OcclusionSpec(status="explicit",
                             geometry=[{"occluder_id": 1, "t_occluded_s": 5.0}])
        base = GH.generate(ctx, spec)
        half = GH.generate(ctx, spec, lane_prior=0.5)
        self.assertAlmostEqual(half.total_mass, 0.5 * base.total_mass, places=6)
        # p_merge 高于阈值 → 进入求解；低于阈值 → 保留未知
        low = GH.generate(ctx, spec, tau_occ=1.1)
        self.assertEqual(low.merge_decision, "keep_unknown")
        high = GH.generate(ctx, spec, tau_occ=0.0)
        self.assertEqual(high.merge_decision, "merge_to_solver")
        self.assertGreater(low.p_merge, 0.0)

    def test_first_visible_traceability(self):
        ctx = make_ctx(frame=9)
        spec = OcclusionSpec(status="first_visible", first_visible={2: 20})
        gs = GH.generate(ctx, spec)
        self.assertTrue(gs.hypotheses)
        h = gs.hypotheses[0]
        self.assertEqual(h.first_visible_frame, 20)
        self.assertEqual(h.provenance.get("source"), "first_visible")


class TestMetricsAndTrainingData(unittest.TestCase):
    def test_ade_fde_exact(self):
        a = [[0.0, 0.0], [0.0, 3.0]]
        b = [[0.0, 0.0], [0.0, 1.0]]
        self.assertAlmostEqual(MT.ade(a, b), 1.0)
        self.assertAlmostEqual(MT.fde(a, b), 2.0)

    def test_evaluate_marks_small_n_unavailable(self):
        rows = [{"modes": [{"mode_id": 0, "xy": [[0, 0], [0, 1]], "prob": 1.0,
                            "sigma_m": 0.3}],
                 "gt_xy": [[0, 0], [0, 1]], "p_unknown": 0.0}]
        res = MT.evaluate(rows, n_min=20)
        self.assertFalse(res["available"])
        self.assertEqual(res["n"], 1)

    def test_resample_and_split(self):
        xy = [[0.0, 0.0], [0.0, 10.0]]
        out = TD.resample_polyline(xy, [0.0, 2.0], dt=0.5, horizon_s=2.0)
        self.assertEqual(out.shape, (4, 2))
        self.assertAlmostEqual(out[-1, 1], 10.0)
        s = TD.split_recordings(list(range(10)), seed=1)
        self.assertTrue(s["train"] and s["val"] and s["test"])
        self.assertFalse(set(s["train"]) & set(s["test"]))
        h1 = TD.split_hash(s, 1, {"a": 1})
        h2 = TD.split_hash(s, 1, {"a": 1})
        self.assertEqual(h1, h2)


class TestCalibration(unittest.TestCase):
    def test_fit_and_quality(self):
        rng = np.random.RandomState(0)
        n = 60
        logits = np.zeros((n, 7))
        y = (rng.rand(n) < 0.3).astype(bool)
        logits[:, -1] = np.where(y, 2.0, -2.0) + rng.randn(n) * 0.2
        cal = CAL.fit_unknown(logits, y, target_miss=0.2)
        self.assertEqual(cal["status"], "ok")
        self.assertIsNotNone(cal["calibration_id"])
        self.assertGreater(cal["p_u_star"], 0.0)
        q = CAL.quality(cal, logits, y)
        self.assertTrue(q["available"])
        self.assertLess(q["brier"], 0.25)

    def test_test_split_rejected(self):
        with self.assertRaises(ValueError):
            CAL.fit_unknown(np.zeros((20, 7)), [False] * 20, calibration_split="test")


if __name__ == "__main__":
    unittest.main()

class TestGhostBudgetInPrediction(unittest.TestCase):
    def test_ghosts_are_scaled_to_pu_and_traceable(self):
        td = tempfile.mkdtemp()
        import torch
        torch.manual_seed(0)
        model = build_model(ModelSpec(k_modes=6, future_len=30))
        path = save_checkpoint(os.path.join(td, "m.pt"), model, {"kind": "unit-test"})
        pr = Predictor(checkpoint_path=path, horizon_s=3.0, dt=0.1)
        ctx = make_ctx()
        spec = OcclusionSpec(status="explicit",
                             geometry=[{"occluder_id": 3, "t_occluded_s": 5.0,
                                        "n_hypotheses": 3}])
        gs = GH.generate(ctx, spec, horizon_s=3.0, dt=0.1)
        b = pr.predict(ctx, ghost_set=gs)
        d = b.to_dict()
        gh = d["ghosts"]
        self.assertLessEqual(gh["total_mass"], d["p_unknown"] + 1e-9)
        self.assertTrue(gh["scaled"] or gh["total_mass"] <= d["p_unknown"] + 1e-9)
        self.assertTrue(all("source_id" in h for h in gh["hypotheses"]))
        b.check()

class TestJointHypotheses(unittest.TestCase):
    def test_joint_mass_conserved_and_traceable(self):
        from experiments.prediction import joint as JT
        ctx = make_ctx()
        import torch
        torch.manual_seed(0)
        model = build_model(ModelSpec(k_modes=4, future_len=30))
        path = save_checkpoint(os.path.join(tempfile.mkdtemp(), "m.pt"), model, {"k": 4})
        pr = Predictor(checkpoint_path=path, horizon_s=3.0, dt=0.1)
        b1 = pr.predict(ctx)
        b2 = pr.predict(ctx)
        js = JT.combine([b1, b2], top_m=3, max_combos=4)
        m = js.check()
        self.assertAlmostEqual(m["represented"] + m["unrepresented"], 1.0, places=9)
        self.assertLessEqual(len(js.samples), 4)
        self.assertTrue(all(len(s.agent_ids) == 2 for s in js.samples))


class TestPhysicalLRPAndSanity(unittest.TestCase):
    def test_sanity_rejects_900m_mode(self):
        from types import SimpleNamespace
        b = SimpleNamespace(dt=0.2, horizon_s=5.0,
                            modes=[SimpleNamespace(xy=[[0.0, 0.0], [900.0, 0.0]])])
        with self.assertRaises(PredictionSanityError):
            check_batch(b)

    def test_physical_lrp_crosses(self):
        ctx = make_ctx()
        # ego 1 at origin moving +x; other 2 at 8 m stationary
        from experiments.scene_contract import TrackState
        ctx.tracks[1][ctx.frame] = TrackState(
            track_id=1, frame=ctx.frame, timestamp=ctx.frame / 10.0, position=(0.0, 0.0),
            velocity=(10.0, 0.0), acceleration=(0.0, 0.0), yaw=0.0,
            dimensions=(2.0, 1.5, 4.5), cls="car")
        ctx.tracks[2][ctx.frame] = TrackState(
            track_id=2, frame=ctx.frame, timestamp=ctx.frame / 10.0, position=(8.0, 0.0),
            velocity=(0.0, 0.0), acceleration=(0.0, 0.0), yaw=0.0,
            dimensions=(2.0, 1.5, 4.5), cls="car")
        ego = PredictionBatch(
            model_type="cv", checkpoint_id=None, calibration_id=None,
            dataset="synthetic", recording_id=1, ego_id=1, frame=ctx.frame,
            horizon_s=5.0, dt=0.2, k=1,
            coordinate_transform={"origin": [0, 0], "yaw": 0, "scale_m": 1,
                                  "frame": "world_xz"},
            modes=[TrajectoryMode(mode_id=0, xy=[[i * 2.0, 0.0] for i in range(1, 26)],
                                  prob=1.0, sigma_m=0.5)], p_unknown=0.0)
        other = PredictionBatch(
            model_type="cv", checkpoint_id=None, calibration_id=None,
            dataset="synthetic", recording_id=1, ego_id=2, frame=ctx.frame,
            horizon_s=5.0, dt=0.2, k=1,
            coordinate_transform={"origin": [8, 0], "yaw": 0, "scale_m": 1,
                                  "frame": "world_xz"},
            modes=[TrajectoryMode(mode_id=0, xy=[[8.0, 0.0]] * 25,
                                  prob=1.0, sigma_m=0.5)], p_unknown=0.0)
        r = PL.compute(ctx, {1: ego, 2: other}, a_max=6.0, t_delay=0.3, dt=0.2)
        self.assertEqual(r["status"], "ok")
        self.assertGreater(r["lrp_probability"], 0.0)
        self.assertIsNotNone(r["earliest_s"])


class TestPredictionSpeedClamp(unittest.TestCase):
    """归一化残差 × 大 scale 会瞬移：逐步位移必须被钳到物理速度上限。"""

    def test_clamp_bounds_step_displacement(self):
        from experiments.prediction.predictor import clamp_step_speed
        p, n = clamp_step_speed([[0.0, 0.0], [100.0, 0.0]], 0.2, 45.0)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(float(p[1][0] - p[0][0]), 45.0 * 0.2, places=6)

    def test_clamp_keeps_direction_and_short_steps(self):
        from experiments.prediction.predictor import clamp_step_speed
        p, n = clamp_step_speed([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], 0.2, 45.0)
        self.assertEqual(n, 0)
        self.assertAlmostEqual(float(p[1][0]), 1.0)
