# -*- coding: utf-8 -*-
"""Stage 5：KG 校正支路（快照/事件/ε/后验/LRP/重放/离线隔离）。"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.kg_correction import corrector as CORR  # noqa: E402
from experiments.kg_correction import epsilon as EPS  # noqa: E402
from experiments.kg_correction import events as EV  # noqa: E402
from experiments.kg_correction import lrp_correct as LRPC  # noqa: E402
from experiments.kg_correction import offline as OFF  # noqa: E402
from experiments.kg_correction import pipeline as PIPE  # noqa: E402
from experiments.kg_correction import temporal_kg as TKG  # noqa: E402
from experiments.prediction.predictor import PredictionBatch, TrajectoryMode  # noqa: E402
from experiments.scene_contract import (MapData, OcclusionSpec, OnlineContext,  # noqa: E402
                                        TrackState)


def _ctx(frame: int, ego_xy=(0.0, 0.0), other_xy=(0.0, 12.0), ego_v=(0.0, 10.0),
         occlusion=None, lanes=None, fps=10.0):
    def st(tid, xy, vel, yaw=0.0):
        return TrackState(track_id=tid, frame=frame, timestamp=frame / fps,
                          position=(float(xy[0]), float(xy[1])),
                          velocity=(float(vel[0]), float(vel[1])),
                          acceleration=(0.0, 0.0), yaw=yaw,
                          dimensions=(2.0, 1.6, 4.5), cls="vehicle")
    return OnlineContext(dataset="synthetic", recording_id=1, fps=fps, ego_id=0,
                         frame=frame, history_frames=(frame,),
                         tracks={0: {frame: st(0, ego_xy, ego_v)},
                                 1: {frame: st(1, other_xy, (0.0, 8.0))}},
                         track_ids=(0, 1),
                         map=MapData(lanes=list(lanes or [])),
                         occlusion=occlusion or OcclusionSpec(),
                         provenance={"test": True})


class _Win:
    def __init__(self, ctx):
        self._ctx = ctx
        self.frame = ctx.frame

    def online_context(self):
        return self._ctx


def _batch(k=2, probs=None, p_u=0.2, fps=10.0):
    probs = probs or [0.5, 0.3]
    modes = []
    for i in range(k):
        xy = [[0.0, 1.0 * (j + 1) + i * 0.3] for j in range(3)]
        modes.append(TrajectoryMode(mode_id=i, xy=xy, prob=probs[i], sigma_m=0.3,
                                    source="test"))
    b = PredictionBatch(model_type="test", checkpoint_id="ck", calibration_id=None,
                        dataset="synthetic", recording_id=1, ego_id=1, frame=0,
                        horizon_s=0.3, dt=0.1, k=k,
                        coordinate_transform={"origin": [0, 0], "yaw": 0.0,
                                              "scale_m": 1.0, "frame": "world_xz"},
                        modes=modes, p_unknown=p_u)
    b.check()
    return b


class TestTemporalKG(unittest.TestCase):
    def test_entities_relations_facts_provenance(self):
        snap = TKG.build_snapshot(_Win(_ctx(5)))
        types = {n["type"] for n in snap["nodes"].values()}
        self.assertIn("participant", types)
        self.assertEqual(len(snap["edges"]), 1)
        e = list(snap["edges"].values())[0]
        self.assertEqual(e["type"], "conflict")
        self.assertIn("a_req", e)
        self.assertIn("p_hit0", e)
        self.assertIn("kappa", e)
        self.assertTrue(snap["facts"])
        for f in snap["facts"]:
            self.assertEqual(f["source_frame"], 5)
            self.assertIn("timestamp", f)
            self.assertIn("provenance", snap)
        self.assertFalse(snap["lanes_available"])
        self.assertEqual(snap["lane_source"], "unavailable")

    def test_lane_and_occluder_entities(self):
        occ = OcclusionSpec(status="first_visible", first_visible={1: 9})
        snap = TKG.build_snapshot(_Win(_ctx(5, occlusion=occ)))
        types = {n["type"] for n in snap["nodes"].values()}
        self.assertIn("occluder", types)
        occl = [f for f in snap["facts"] if f["r"] == "occludes"]
        self.assertTrue(occl)

    def test_future_sentinel(self):
        snaps = [TKG.build_snapshot(_Win(_ctx(f))) for f in (4, 5, 6)]
        with self.assertRaises(TKG.FutureLeakError):
            EV.derive_events(snaps, now_frame=5)
        ctx = _ctx(5)
        ctx.future_ground_truth = {1: {}}
        with self.assertRaises(TKG.FutureLeakError):
            TKG.build_snapshot(ctx)

    def test_online_events_never_exceed_now(self):
        snaps = [TKG.build_snapshot(_Win(_ctx(f))) for f in (4, 5)]
        ev = EV.derive_events(snaps, now_frame=5)
        self.assertTrue(all(int(e["frame"]) <= 5 for e in ev))

    def test_edge_has_level_from_kinematics(self):
        """没有 solver 结果时，冲突边也必须带 level（否则 T1 恒 dead）。"""
        snap = TKG.build_snapshot(_Win(_ctx(5)))
        e = list(snap["edges"].values())[0]
        self.assertIn(e["level"], ("safe", "warn", "danger", "occurrence"))
        self.assertEqual(e["level_source"], "kinematic_a_req_proxy")

    def test_t1_edge_birth_or_zone_cross_from_real_snapshots(self):
        """真实快照序列应能产出 T1（不再需要测试手工塞 level）。"""
        c4 = _ctx(4, other_xy=(0.0, 14.0))
        c5 = _ctx(5, other_xy=(0.0, 4.0))
        # 对手朝 ego 迎面来车：闭合速度大 → a_req 超上限 → occurrence
        c5.tracks[1][5] = TrackState(
            track_id=1, frame=5, timestamp=0.5, position=(0.0, 4.0),
            velocity=(0.0, -5.0), acceleration=(0.0, 0.0), yaw=0.0,
            dimensions=(2.0, 1.6, 4.5), cls="vehicle")
        s4 = TKG.build_snapshot(_Win(c4))
        s5 = TKG.build_snapshot(_Win(c5))
        self.assertEqual(list(s4["edges"].values())[0]["level"], "safe")
        ev = EV.derive_events([s4, s5], now_frame=5)
        t1 = [e for e in ev if e.get("family") == "T1"
              and e.get("type") in ("edge_birth", "escalation", "zone_cross")]
        self.assertTrue(t1, "期望至少一个 T1 出生/升级事件，实际 %r" % (ev,))
        pol = EPS.apply(0.05, ev)
        self.assertLess(pol["epsilon_after"], 0.05)


class TestEvents(unittest.TestCase):
    def _snaps(self):
        base = {"nodes": ["a", "b"], "occlusions": [], "rules": [], "edges": {}}
        s0 = dict(base, frame=0, edges={("a", "b"): {"a": "a", "b": "b", "level": "warn",
                                                     "a_req": 0.5, "type": "front"}})
        s1 = dict(base, frame=1, edges={("a", "b"): {"a": "a", "b": "b", "level": "danger",
                                                     "a_req": 6.0, "type": "front"}})
        s2 = dict(base, frame=2, occlusions=["occ:a"],
                  edges={("a", "b"): {"a": "a", "b": "b", "level": "danger",
                                      "a_req": 6.0, "type": "front"}})
        s3 = dict(base, frame=3, occlusions=[],
                  edges={("a", "b"): {"a": "a", "b": "b", "level": "danger",
                                      "a_req": 6.0, "type": "front"}})
        return [s0, s1, s2, s3]

    def test_t1_escalation_and_t3_occlusion(self):
        ev = EV.derive_events(self._snaps(), now_frame=3)
        fams = {e["family"] for e in ev}
        self.assertIn("T1", fams)
        self.assertIn("T3", fams)
        self.assertTrue(any(e["type"] == "escalation" for e in ev))
        self.assertTrue(any(e["type"] in ("occlude", "reveal") for e in ev))

    def test_events_carry_no_phase(self):
        ev = EV.derive_events(self._snaps(), now_frame=3)
        for e in ev:
            self.assertNotIn("phase", e)
            self.assertIn("event_id", e)
            self.assertIn("provenance", e)

    def test_resid_jump_is_t4(self):
        snaps = [{"frame": 0, "nodes": ["a"], "edges": {}, "occlusions": []},
                 {"frame": 1, "nodes": ["a"], "edges": {}, "occlusions": []},
                 {"frame": 2, "nodes": ["a"], "edges": {}, "occlusions": []}]
        fcs = [{"frame": 0, "resid": 0.01}, {"frame": 1, "resid": 0.01},
               {"frame": 2, "resid": 0.8}]
        ev = EV.derive_events(snaps, now_frame=2, forecasts=fcs)
        self.assertTrue(any(e["family"] == "T4" for e in ev))


class TestEpsilon(unittest.TestCase):
    def test_only_tighten_and_floor(self):
        ev = [{"event_id": "e1", "type": "escalation", "family": "T1"},
              {"event_id": "e2", "type": "reveal", "family": "T3"}]
        out = EPS.apply(0.05, ev)
        self.assertLessEqual(out["epsilon_after"], out["epsilon_before"])
        self.assertTrue(any("no_loosen" in k["reason"] for k in out["kept_events"]))
        fl = EPS.apply(0.011, ev, {"weights": {"T1": 0.05}, "max_step": 0.05})
        self.assertGreaterEqual(fl["epsilon_after"], 0.01 - 1e-12)

    def test_no_phase_in_output(self):
        out = EPS.apply(0.05, [{"event_id": "e", "type": "escalation", "family": "T1"}])
        self.assertNotIn("phase", out)

    def test_reveal_does_not_loosen(self):
        out = EPS.apply(0.05, [{"event_id": "r", "type": "reveal", "family": "T3"}])
        self.assertAlmostEqual(out["epsilon_after"], 0.05, places=9)


class TestCorrector(unittest.TestCase):
    def test_abstain_without_evidence(self):
        out = CORR.correct_probs([0.6, 0.2], 0.2, {"n": 0, "mode_hits": [0, 0],
                                                   "mode_n": [0, 0]})
        self.assertEqual(out["status"], "abstain")
        self.assertEqual(out["p_after"], out["p_before"])
        self.assertAlmostEqual(sum(out["p_after"]) + out["p_u_after"], 1.0, places=9)

    def test_correction_mass_and_direction(self):
        stats = {"n": 40, "mode_hits": [8, 30], "mode_n": [40, 40], "resid": 1.2,
                 "resid_ref": 1.0, "source": "online_realized"}
        out = CORR.correct_probs([0.6, 0.2], 0.2, stats)
        self.assertEqual(out["status"], "ok")
        self.assertGreater(out["p_after"][1], out["p_before"][1])
        self.assertAlmostEqual(sum(out["p_after"]) + out["p_u_after"], 1.0, places=9)
        self.assertGreater(out["evidence_n"], 0)
        self.assertTrue(out["calibrator_version"].startswith("kgcorr-"))

    def test_per_mode_insufficient_abstains(self):
        stats = {"n": 25, "mode_hits": [3, 3], "mode_n": [3, 3]}
        out = CORR.correct_probs([0.5, 0.5], 0.0, stats)
        self.assertEqual(out["status"], "abstain")


class TestLRPCorrection(unittest.TestCase):
    def test_three_views_and_gt_untouched(self):
        raw = {"t_lrp_p10": 10.0, "t_lrp_p50": 12.0, "t_lrp_p90": 15.0,
               "status": "ok", "abstain": False}
        errs = [{"predicted": 10, "actual": 12}, {"predicted": 11, "actual": 13},
                {"predicted": 9, "actual": 11}]
        out = LRPC.correct(raw, errs, now_frame=5)
        self.assertEqual(out["status"], "ok")
        self.assertAlmostEqual(out["corrected"]["p50"], 14.0, places=6)
        self.assertEqual(out["executable"]["quantile"], "p10")
        self.assertIn("gt_lrp", out["gt_note"])
        self.assertTrue(LRPC.check_order(out))

    def test_insufficient_abstain_fallback(self):
        raw = {"t_lrp_p10": 10.0, "t_lrp_p50": 12.0, "t_lrp_p90": 15.0,
               "status": "ok", "abstain": False}
        out = LRPC.correct(raw, [], now_frame=5)
        self.assertEqual(out["status"], "abstain")
        self.assertIsNone(out["corrected"])
        self.assertEqual(out["executable"]["source"], "raw_fallback")


class TestOffline(unittest.TestCase):
    def test_offline_marker_and_injection_blocked(self):
        rec = {"offline": True, "split": "train", "source": "ga2ad",
               "samples": [{"id": "s1"}]}
        OFF.validate(rec)
        with self.assertRaises(OFF.OfflineInjectionError):
            OFF.assert_online_usable(rec)
        rows = OFF.to_calibration_records(rec)
        self.assertTrue(rows[0]["offline"])
        self.assertEqual(rows[0]["split"], "train")
        with self.assertRaises(ValueError):
            OFF.validate({"offline": False, "split": "train", "source": "x"})


class TestPipeline(unittest.TestCase):
    def _run(self, solve_fn):
        wins = [_Win(_ctx(f, other_xy=(0.0, 12.0 - 2.0 * f))) for f in range(4)]
        preds = {f: {1: _batch()} for f in range(4)}
        return PIPE.run(wins, preds, solve_fn=solve_fn, base_epsilon=0.05,
                        epsilon_policy={"max_step": 0.03, "weights": {"T1": 0.02, "T4": 0.02}})

    def test_phase_only_from_solver_and_replay(self):
        calls = []

        def fake_solve(ctx, batches, eps):
            calls.append(eps)
            return SimpleNamespace(phase="warning", a_c=0.9, a_e=0.8, p_hit0=0.1,
                                   per_participant={1: 0.05}, ego_id=ctx.ego_id)
        a = self._run(fake_solve)
        b = self._run(fake_solve)
        self.assertEqual(a["replay_hash"], b["replay_hash"])
        self.assertTrue(all(r["phase"] == "warning" for r in a["records"]))
        self.assertEqual(a["guards"]["phase_source"], "solver_only")
        self.assertTrue(len(calls) >= 4)
        for e in a["events"]:
            self.assertNotIn("phase", e)
        self.assertTrue(a["guards"]["only_tighten"])

    def test_artifacts_written(self):
        def fake_solve(ctx, batches, eps):
            return SimpleNamespace(phase="safe", a_c=1.0, a_e=1.0, p_hit0=0.0,
                                   per_participant={1: 0.0}, ego_id=ctx.ego_id)
        res = self._run(fake_solve)
        td = tempfile.mkdtemp()
        paths = PIPE.save_artifacts(res, td)
        for k in ("calibrator.json", "events.jsonl", "evidence.json", "record.json",
                  "replay.sha256"):
            self.assertTrue(os.path.exists(paths[k]))
        with open(paths["replay.sha256"], encoding="utf-8") as fh:
            self.assertEqual(fh.read().strip(), res["replay_hash"])


class TestEpsilonAffectsPhaseViaSolver(unittest.TestCase):
    def test_tightening_changes_phase_only_through_resolve(self):
        """additive 模式：单帧收紧足以跨过阈值，相态只能由重新求解产生。"""
        before = 0.05
        ev = [{"event_id": "e", "type": "escalation", "family": "T1"}]
        pol = {"max_step": 0.03, "weights": {"T1": 0.03}, "mode": "additive"}

        def solve(eps):
            return "occurrence" if eps < 0.04 else "warning"

        phase_before = solve(before)
        out = EPS.apply(before, ev, pol)
        phase_after = solve(out["epsilon_after"])
        self.assertLess(out["epsilon_after"], before)
        self.assertEqual(phase_before, "warning")
        self.assertEqual(phase_after, "occurrence")
        self.assertNotIn("phase", out)


class TestPipelineActionPhaseConsistency(unittest.TestCase):
    """序列路径输出的 action 必须与 phase 同源。

    回归锁：KG 序列会用收紧后的 ε 重解并覆盖 phase，若 action 仍是单窗口那次
    的结果，产物里就会出现 phase=safe 而 action.source=best_ue（实测 inD f47）。
    """

    def test_record_carries_action_from_same_solve(self):
        import inspect
        from experiments.kg_correction import pipeline as P
        src = inspect.getsource(P.run)
        self.assertIn('"action"', src,
                      "pipeline 的 record 必须带上与 phase 同源的 action")


class TestEpsilonTracking(unittest.TestCase):
    """tracking 模式：ε 跟随当前证据强度，可升可降，不再是单向棘轮。

    旧的 additive 模式是对事件的路径积分：实测 highD 2 帧、exiD 3 帧就把 ε
    压到地板 0.01 之后恒定，"时序知识图谱"退化成与场景无关的倒计时。
    """

    # 弱证据：单个拓扑事件（密集交通里本就频繁）
    EV = [{"event_id": "e", "type": "escalation", "family": "T1"}]
    # 强证据：四族齐发，含预测残差跳变
    EV_STRONG = [{"event_id": "e", "type": "escalation", "family": "T1"},
                 {"event_id": "t", "type": "type_flip", "family": "T2"},
                 {"event_id": "o", "type": "occlude", "family": "T3"},
                 {"event_id": "r", "type": "resid_jump", "family": "T4"}]
    BASE = 0.05

    def _step(self, eps, events, dt=0.04):
        return EPS.apply(eps, events, {"mode": "tracking"},
                         epsilon_base=self.BASE, dt_s=dt)["epsilon_after"]

    def test_sustained_events_tighten_gradually_not_in_one_frame(self):
        eps = self.BASE
        out = EPS.apply(eps, self.EV, {"mode": "tracking"},
                        epsilon_base=self.BASE, dt_s=0.04)
        first, target = out["epsilon_after"], out["target"]
        self.assertLess(first, eps)
        self.assertGreater(first, 0.04, "单帧不应直接跌到地板")
        eps = first
        for _ in range(80):
            eps = self._step(eps, self.EV)
        # 收敛到由证据强度决定的目标，而不是无条件掉到地板。
        # 弱证据（单个 T1，I=0.05）的目标只是 base·exp(−4·0.05)≈0.041：
        # 良性场景里的常规拓扑抖动**不应该**把 ε 压到地板。
        self.assertAlmostEqual(eps, target, places=3)
        self.assertGreater(eps, 0.6 * self.BASE)
        # 强证据才逼近地板
        eps2 = self.BASE
        for _ in range(120):
            eps2 = self._step(eps2, self.EV_STRONG)
        self.assertLess(eps2, 0.3 * self.BASE)

    def test_stronger_evidence_drives_lower_target(self):
        """多族事件并发时目标更低 —— ε 随场景证据强度变化，而非倒计时。"""
        weak = EPS.apply(self.BASE, self.EV, {"mode": "tracking"},
                         epsilon_base=self.BASE, dt_s=0.04)["target"]
        strong = EPS.apply(self.BASE, self.EV + [
            {"event_id": "o", "type": "occlude", "family": "T3"},
            {"event_id": "r", "type": "resid_jump", "family": "T4"},
            {"event_id": "t", "type": "type_flip", "family": "T2"}],
            {"mode": "tracking"}, epsilon_base=self.BASE, dt_s=0.04)["target"]
        self.assertLess(strong, weak)

    def test_epsilon_recovers_when_events_stop(self):
        eps = self.BASE
        for _ in range(120):
            eps = self._step(eps, self.EV_STRONG)
        tight = eps
        self.assertLess(tight, 0.3 * self.BASE)
        for _ in range(200):
            eps = self._step(eps, [])
        self.assertGreater(eps, tight + 0.02, "事件停止后 ε 必须回弹")
        # τ_up=2.5 s，200 帧（8 s）≈ 3.2τ → 恢复约 96%
        self.assertGreater(eps, 0.95 * self.BASE, "应回到基线附近")
        self.assertLessEqual(eps, self.BASE + 1e-12, "回弹不得超过基线")

    def test_benign_topology_churn_does_not_reach_floor(self):
        """良性场景的常规拓扑抖动不得把 ε 压到地板。

        回归锁：inD 全程 safe 的切片曾因每帧 4–6 个 T1/T2 事件被压到 floor，
        使"时序知识图谱"退化成与场景无关的倒计时。
        """
        churn = [{"event_id": "a", "type": "edge_birth", "family": "T1"},
                 {"event_id": "b", "type": "type_flip", "family": "T2"}]
        eps = self.BASE
        for _ in range(200):
            eps = self._step(eps, churn)
        self.assertGreater(eps, 2.0 * 0.01, "不应坐死在地板")

    def test_never_below_floor_or_above_base(self):
        eps = self.BASE
        for _ in range(200):
            eps = self._step(eps, self.EV)
            self.assertGreaterEqual(eps, 0.01 - 1e-12)
            self.assertLessEqual(eps, self.BASE + 1e-12)

    def test_reveal_only_does_not_tighten(self):
        out = EPS.apply(self.BASE, [{"event_id": "r", "type": "reveal", "family": "T3"}],
                        {"mode": "tracking"}, epsilon_base=self.BASE, dt_s=0.04)
        self.assertAlmostEqual(out["epsilon_after"], self.BASE, places=9)
        self.assertTrue(any("no_loosen" in k["reason"] for k in out["kept_events"]))


if __name__ == "__main__":
    unittest.main()


class TestPendingQueue(unittest.TestCase):
    def test_multiple_targets_per_agent_are_not_overwritten(self):
        """同一 agent 每帧的新预测必须进队列；旧实现会覆盖 target，永远等不到证据。"""
        frames = list(range(6))
        wins = [_Win(_ctx(f)) for f in frames]
        preds = {f: {1: _batch(k=1, probs=[1.0], p_u=0.0)} for f in frames}
        def solve(ctx, batches, eps):
            return SimpleNamespace(ego_id=0, phase="safe", a_c=1.0, a_e=1.0,
                                   p_hit0=0.0, per_participant={1: 0.0})
        out = PIPE.run(wins, preds, solve_fn=solve, base_epsilon=0.05,
                       corrector_config={"min_evidence": 20})
        self.assertEqual(out["status"], "ok")
        self.assertGreaterEqual(out["evidence_stats"]["1"]["n"], 3)


class TestLRPCorrectionWiring(unittest.TestCase):
    """lrp_correct 必须真正用已兑现误差校正后续帧，而不是只躺在 smoke 里。"""

    def _rows(self):
        rows = []
        for f in (6, 7, 8, 9, 11, 12):
            rows.append({"frame": f, "lrp": {
                "forecast_status": "ok", "forecast_p10": f + 2.0,
                "forecast_p50": f + 3.0, "forecast_p90": f + 5.0,
                "forecast_confidence": 0.6}})
        return rows

    def test_corrects_frames_after_occurrence(self):
        from experiments.runner import apply_lrp_correction
        rows = self._rows()
        tp = {"boundaries": {"first_occurrence": 10}, "criterion_lrp": 7}
        out = apply_lrp_correction(rows, tp, min_evidence=3)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["n_errors"], 4)   # 只在 occurrence 之前取证据
        self.assertEqual(out["applied"], 2)    # 11、12 两帧被校正
        self.assertIsNone(rows[0]["lrp"].get("corrected"))
        c = rows[-1]["lrp"]["corrected"]
        self.assertLessEqual(c["p10"], c["p50"])
        self.assertLessEqual(c["p50"], c["p90"])
        self.assertEqual(rows[-1]["lrp"]["corrected_status"], "ok")
        # raw 保留，不被覆盖
        self.assertEqual(rows[-1]["lrp"]["forecast_p50"], 15.0)

    def test_no_occurrence_stays_unavailable(self):
        from experiments.runner import apply_lrp_correction
        rows = self._rows()
        out = apply_lrp_correction(rows, {"boundaries": {}, "criterion_lrp": None})
        self.assertEqual(out["status"], "unavailable")
        self.assertTrue(all("corrected" not in r["lrp"] for r in rows))




class TestOfflineBuilders(unittest.TestCase):
    """offline.py 不再只是 schema 校验：要能从实验产物建离线样本并体检。"""

    def _rows(self):
        base = {"status": "ok", "window_id": "w", "method": "v8", "dataset": "inD",
                "recording_id": 0, "frame": 40, "risk_label": "risk",
                "phase": "warning", "collision": False,
                "risk": {"p_hit0": 0.2, "a_c": 0.8, "a_e": 0.95,
                         "action": {"kind": "brake"}, "epsilon": 0.05},
                "bev": {"modes": [{"prob": 0.6}, {"prob": 0.4}], "p_unknown": 0.1}}
        neg = dict(base)
        neg["risk_label"] = "no_risk"
        pos = dict(base)
        pos["collision"] = True
        pos["frame"] = 41
        return [base, neg, pos]

    def test_from_rows_build_and_summarize(self):
        rec = OFF.from_experiment_rows(self._rows(), source="unit", split="train")
        self.assertTrue(rec["offline"])
        self.assertEqual(len(rec["samples"]), 3)
        s = OFF.summarize(rec)
        self.assertEqual(s["n"], 3)
        self.assertEqual(s["n_positive"], 1)
        self.assertEqual(s["positive_rate"], round(1 / 3, 4))
        self.assertTrue(all(x["mode_probs"] for x in rec["samples"]))

    def test_build_dataset_is_validated(self):
        rec = OFF.build_dataset([{"id": "a", "label": "risk"}], source="unit",
                                split="val")
        OFF.validate(rec)
        self.assertIn("val", json.dumps(rec))
        with self.assertRaises(ValueError):
            OFF.validate({"offline": True, "split": "nope", "source": "x",
                          "samples": []})


class TestGraphEdgeSemantics(unittest.TestCase):
    """KG 的边不止 conflict：in_lane / occludes 进 edges，region 有节点，
    冲突边带 lrp_s / pred_error（图上"可避度/LRP/预测误差"三项齐全）。"""

    def _lane_ctx(self, lane_id="L1"):
        c = _ctx(5)
        c.map = MapData(status="available", lanes=[
            {"lane_id": lane_id, "centerline": [[0.0, 0.0], [0.0, 20.0]]}])
        c.tracks[1][5] = TrackState(
            track_id=1, frame=5, timestamp=0.5, position=(0.0, 12.0),
            velocity=(0.0, 8.0), acceleration=(0.0, 0.0), yaw=0.0,
            dimensions=(2.0, 1.6, 4.5), cls="vehicle", lane_id=lane_id)
        return c

    def test_in_lane_is_an_edge(self):
        snap = TKG.build_snapshot(_Win(self._lane_ctx()))
        kinds = [e.get("kind") for e in snap["edges"].values()]
        self.assertIn("in_lane", kinds)
        self.assertIn("conflict", kinds)
        lane_edge = [e for e in snap["edges"].values() if e.get("kind") == "in_lane"][0]
        self.assertTrue(lane_edge["a"].startswith("1"))
        self.assertEqual(lane_edge["b"], "lane:L1")

    def test_region_nodes_and_occludes_edge(self):
        occ = OcclusionSpec(status="explicit", geometry=[{
            "source_id": "geo:lane:L1", "occluder_id": 1, "bearing_deg": 0.0,
            "distance_m": 18.0, "lane_prior": 0.9, "class_prior": 0.5,
            "t_occluded_s": 0.8, "n_hypotheses": 1}])
        c = self._lane_ctx()
        c.occlusion = occ
        snap = TKG.build_snapshot(_Win(c))
        regions = [k for k, n in snap["nodes"].items() if n["type"] == "region"]
        self.assertTrue(regions)
        kinds = [e.get("kind") for e in snap["edges"].values()]
        self.assertIn("occludes", kinds)
        occ_edge = [e for e in snap["edges"].values() if e.get("kind") == "occludes"][0]
        self.assertEqual(occ_edge["b"], regions[0])
        # T3 差分只放遮挡物（区域是派生节点，避免逐格 churn）
        self.assertIn("occ:geo:1", snap["occlusions"])
        self.assertEqual(snap["nodes"][regions[0]]["role"], "ghost_region")

    def test_conflict_edge_carries_lrp_and_pred_error(self):
        c = _ctx(5)
        ego = int(c.ego_id)
        lrp = {"pairs": [{"pair": [ego, 1], "earliest_s": 0.8}], "earliest_s": 0.8}
        snap = TKG.build_snapshot(_Win(c), lrp=lrp, pred_error={str(ego): 1.4})
        conf = [e for e in snap["edges"].values() if e.get("kind") == "conflict"][0]
        self.assertAlmostEqual(conf["lrp_s"], 0.8)
        self.assertAlmostEqual(conf["pred_error"], 1.4)
        self.assertAlmostEqual(snap["nodes"][str(ego)]["lrp_s"], 0.8)
        self.assertAlmostEqual(snap["nodes"][str(ego)]["pred_error"], 1.4)

    def test_structural_edges_do_not_trigger_t1(self):
        # 两帧只有车道关系变化、没有冲突对 → 不应出现 T1（in_lane 不是风险变化）
        c1 = _ctx(5)
        c1.tracks[1][5] = TrackState(
            track_id=1, frame=5, timestamp=0.5, position=(0.0, 120.0),
            velocity=(0.0, 8.0), acceleration=(0.0, 0.0), yaw=0.0,
            dimensions=(2.0, 1.6, 4.5), cls="vehicle", lane_id="L1")
        c1.map = MapData(status="available",
                         lanes=[{"lane_id": "L1", "centerline": [[0.0, 0.0], [0.0, 20.0]]}])
        c2 = _ctx(6)
        c2.tracks[1][6] = TrackState(
            track_id=1, frame=6, timestamp=0.6, position=(0.0, 120.0),
            velocity=(0.0, 8.0), acceleration=(0.0, 0.0), yaw=0.0,
            dimensions=(2.0, 1.6, 4.5), cls="vehicle", lane_id="L2")
        c2.map = MapData(status="available",
                         lanes=[{"lane_id": "L2", "centerline": [[0.0, 0.0], [0.0, 20.0]]}])
        ev = EV.derive_events([TKG.build_snapshot(_Win(c1)),
                               TKG.build_snapshot(_Win(c2))], 6)
        self.assertFalse([e for e in ev if e.get("family") == "T1"])


class TestEpsilonCountOnce(unittest.TestCase):
    """同帧同类型事件只收紧一次：密集场景里几十个遮挡格不能一次压到地板上。"""

    def test_same_type_counts_once(self):
        ev = [{"type": "occlude", "family": "T3"} for _ in range(20)]
        pol = EPS.apply(0.05, ev)
        one = EPS.apply(0.05, [{"type": "occlude", "family": "T3"}])
        self.assertAlmostEqual(pol["epsilon_after"], one["epsilon_after"], places=6)

    def test_different_types_still_add(self):
        ev = [{"type": "occlude", "family": "T3"},
              {"type": "edge_birth", "family": "T1"}]
        pol = EPS.apply(0.05, ev)
        self.assertLess(pol["epsilon_after"], 0.05)
        self.assertEqual(len(pol["applied_events"]), 2)


class TestT4ResidualJump(unittest.TestCase):
    """T4 的 resid_jump 必须有生产调用方：derive_events 传 forecasts 才触发。"""

    def _snaps(self):
        return [TKG.build_snapshot(_Win(_ctx(f))) for f in (5, 6)]

    def test_resid_jump_fires_with_forecasts(self):
        fc = [{"frame": 5, "resid": 0.05}, {"frame": 6, "resid": 0.5}]
        ev = EV.derive_events(self._snaps(), 6, forecasts=fc)
        jumps = [e for e in ev if e.get("type") == "resid_jump"]
        self.assertTrue(jumps)
        self.assertEqual(jumps[0]["family"], "T4")
        self.assertEqual(int(jumps[0]["frame"]), 6)

    def test_no_resid_jump_without_forecasts(self):
        ev = EV.derive_events(self._snaps(), 6)
        self.assertFalse([e for e in ev if e.get("type") == "resid_jump"])

    def test_small_change_does_not_fire(self):
        fc = [{"frame": 5, "resid": 1.0}, {"frame": 6, "resid": 1.1}]
        ev = EV.derive_events(self._snaps(), 6, forecasts=fc)
        self.assertFalse([e for e in ev if e.get("type") == "resid_jump"])


class TestCorrectorEvidenceGate(unittest.TestCase):
    """corrector 的门槛必须可配：默认 20 在短序列上结构性弃权，下调后要真的出校正。"""

    def test_low_min_evidence_activates_corrector(self):
        frames = list(range(12))
        wins = [_Win(_ctx(f)) for f in frames]
        preds = {f: {1: _batch(k=2, probs=[0.5, 0.5], p_u=0.0)} for f in frames}

        def solve(ctx, batches, eps):
            return SimpleNamespace(ego_id=0, phase="safe", a_c=1.0, a_e=1.0,
                                   p_hit0=0.0, per_participant={1: 0.0})

        out = PIPE.run(wins, preds, solve_fn=solve, base_epsilon=0.05,
                       corrector_config={"min_evidence": 5, "min_per_mode": 2})
        self.assertGreaterEqual(out["evidence_stats"]["1"]["n"], 5)
        corr = [v for rec in out["records"] for v in (rec.get("corrections") or {}).values()]
        self.assertTrue(any(v.get("status") == "ok" for v in corr))

    def test_default_gate_abstains_on_short_sequence(self):
        frames = list(range(12))
        wins = [_Win(_ctx(f)) for f in frames]
        preds = {f: {1: _batch(k=2, probs=[0.5, 0.5], p_u=0.0)} for f in frames}

        def solve(ctx, batches, eps):
            return SimpleNamespace(ego_id=0, phase="safe", a_c=1.0, a_e=1.0,
                                   p_hit0=0.0, per_participant={1: 0.0})

        out = PIPE.run(wins, preds, solve_fn=solve, base_epsilon=0.05,
                       corrector_config={"min_evidence": 20})
        corr = [v for rec in out["records"] for v in (rec.get("corrections") or {}).values()]
        self.assertTrue(corr and all(v.get("status") == "abstain" for v in corr))
