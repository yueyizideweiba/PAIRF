# -*- coding: utf-8 -*-
"""Stage 6：闭环 MPC / Executable-LRP / ASM / 控制器选择。"""
from __future__ import annotations

import json
import math
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.control import asm as ASM  # noqa: E402
from experiments.control import controller as CTRL  # noqa: E402
from experiments.control import executable_lrp as EXL  # noqa: E402
from experiments.control import mpc as MPC  # noqa: E402
from experiments.control import registry as REG  # noqa: E402
from experiments.control.plant import EgoState, friction_utilization, step as plant_step  # noqa: E402
from experiments.scene_contract import (MapData, OcclusionSpec, OnlineContext,  # noqa: E402
                                        TrackState)
from experiments.solver.types import Action, ActionRisk  # noqa: E402

PARAMS = {"mu": 0.8, "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75,
          "a_comfort_mps2": 3.0, "a_lat_comfort_mps2": 3.0,
          "t_react": 0.7, "jerk_mps3": 20.0, "model_dt": 0.2}


def _ctx(frame=0, ego_speed=10.0, other_z=14.0):
    ego = TrackState(track_id=0, frame=frame, timestamp=frame / 10.0,
                     position=(0.0, 0.0), velocity=(0.0, ego_speed),
                     acceleration=(0, 0), yaw=0.0, dimensions=(2.0, 1.6, 4.5),
                     cls="vehicle")
    other = TrackState(track_id=1, frame=frame, timestamp=frame / 10.0,
                       position=(0.0, other_z), velocity=(0.0, 8.0),
                       acceleration=(0, 0), yaw=0.0, dimensions=(2.0, 1.6, 4.5),
                       cls="vehicle")
    return OnlineContext(dataset="synthetic", recording_id=1, fps=10.0, ego_id=0,
                         frame=frame, history_frames=(frame,),
                         tracks={0: {frame: ego}, 1: {frame: other}},
                         track_ids=(0, 1), map=MapData(),
                         occlusion=OcclusionSpec(), provenance={"test": True})


def _action(aid, set_name, a_long=0.0, y_lat=0.0):
    return Action(aid, "brake" if abs(y_lat) < 1e-9 else "steer_left",
                  a_long=float(a_long), y_lat=float(y_lat), t_react=0.7,
                  duration=0.6, set_name=set_name)


def _risk(aid, set_name, p, a_long=0.0, y_lat=0.0, cost=0.5):
    r = ActionRisk(action=_action(aid, set_name, a_long, y_lat),
                   p_hit=float(p), known_hit=float(p), unknown_risk=0.0)
    r.cost = float(cost)
    return r


def _result(phase="warning", p_uc=(0.2, 0.05), p_ue=(0.02, 0.01), best=None):
    u0 = _risk("u0", "u0", 0.6 if phase != "safe" else 0.0)
    uc = [_risk("uc-brake", "uc", p_uc[0], a_long=3.0, cost=0.4),
          _risk("uc-brake2", "uc", p_uc[1], a_long=6.0, cost=0.9)]
    ue = [_risk("ue-brake", "ue", p_ue[0], a_long=7.75, cost=1.0),
          _risk("ue-steer", "ue", p_ue[1], y_lat=2.2, cost=1.2)]
    risks = [u0] + uc + ue
    bu = min(uc, key=lambda r: r.p_hit)
    be = min(ue, key=lambda r: r.p_hit)
    return SimpleNamespace(phase=phase, action_risks=risks, best_uc=bu, best_ue=be,
                           best_emergency=be, p_hit0=0.9, a_c=1 - bu.p_hit,
                           a_e=1 - be.p_hit, solver_version="test",
                           per_participant={1: 0.5}, ego_id=0, diagnostics={},
                           residual_risk=None)


class TestPlant(unittest.TestCase):
    def test_low_mu_clamps_and_limits(self):
        st = EgoState(x=0.0, z=0.0, speed=10.0, yaw=0.0)
        a = _action("ue", "ue", a_long=9.0)
        out = plant_step(st, a, dt=0.1, params=dict(PARAMS, mu=0.3))
        ap = out["applied"]
        self.assertLessEqual(ap["a_long"], 0.3 * 9.81 + 1e-6)
        self.assertLessEqual(ap["friction_utilization"], 1.0 + 1e-6)
        self.assertTrue(ap["clamped_by_friction"])
        self.assertNotIn("friction_circle", out["violations"])

    def test_delay_does_not_exceed_jerk_or_cap(self):
        st = EgoState(x=0.0, z=0.0, speed=12.0, yaw=0.0)
        out = plant_step(st, _action("ue", "ue", a_long=7.0, y_lat=2.0), dt=0.1,
                         params=dict(PARAMS, jerk_mps3=5.0), delay_s=0.5)
        self.assertLessEqual(out["applied"]["jerk"], 5.0 + 1e-3)
        self.assertLessEqual(out["applied"]["friction_utilization"], 1.0 + 1e-6)
        self.assertEqual(out["model_mismatch"]["exec_dt"], 0.1)

    def test_model_mismatch_recorded(self):
        st = EgoState(x=0.0, z=0.0, speed=10.0, yaw=0.0)
        out = plant_step(st, _action("ue", "ue", a_long=3.0), dt=0.05,
                         params=dict(PARAMS, model_dt=0.2))
        self.assertIsNotNone(out["model_mismatch"]["note"])


class TestMPCStep(unittest.TestCase):
    def _mpc(self, result_fn, cfg=None, asm=None):
        return MPC.MultimodalMPC(
            ego_id=0, initial_state=EgoState(x=0.0, z=0.0, speed=10.0, yaw=0.0),
            params=PARAMS, cfg=dict({"exec_dt": 0.1}, **(cfg or {})),
            predict_fn=lambda ctx: {}, solve_fn=lambda ctx, p, eps: result_fn(),
            asm=asm, fps=10.0, seed=0)

    def test_only_first_step_and_replan(self):
        m = self._mpc(lambda: _result("warning"))
        ctx = _ctx()
        r0 = m.step(ctx, 0)
        r1 = m.step(_ctx(frame=1), 1)
        self.assertEqual(r0["executed_steps"], 1)
        self.assertEqual(r1["executed_steps"], 1)
        self.assertTrue(r0["replan"] and r1["replan"])
        self.assertAlmostEqual(r1["state_before"]["z"], r0["state_after"]["z"], places=6)
        self.assertGreater(r0["state_after"]["z"], 0.0)
        self.assertNotEqual(r0["chosen_action_id"], None)

    def test_future_context_rejected(self):
        m = self._mpc(lambda: _result("warning"))
        ctx = _ctx()
        ctx.future_ground_truth = {1: {}}
        with self.assertRaises(ValueError):
            m.step(ctx, 0)

    def test_no_feasible_triggers_aeb_rollback(self):
        def hard():
            r = _result("danger", p_uc=(0.6, 0.5), p_ue=(0.4, 0.3))
            return r
        m = self._mpc(hard)
        rec = m.step(_ctx(), 0)
        self.assertTrue(rec["aeb"])
        self.assertIn("no_chance_feasible", rec["rollback_reason"])
        self.assertIn("emergency", rec["policy"])

    def test_five_phase_policies(self):
        expect = {"safe": ("normal_keep", False), "warning": ("monitor_brake", False),
                  "danger": ("comfort_avoid", False),
                  "occurrence": ("minimum_damage_full_brake", True),
                  "impact": ("post_impact_stop", True)}
        for ph, (pol, aeb) in expect.items():
            m = self._mpc(lambda ph=ph: _result(ph))
            rec = m.step(_ctx(), 0)
            self.assertEqual(rec["phase"], ph)
            self.assertEqual(rec["policy"], pol)
            self.assertEqual(rec["aeb"], aeb)

    def test_physical_limits_under_bad_params(self):
        m = self._mpc(lambda: _result("danger"), cfg={"delay_s": 0.6})
        m.params = dict(PARAMS, mu=0.3, jerk_mps3=5.0)
        for i in range(3):
            rec = m.step(_ctx(frame=i), i)
            self.assertLessEqual(rec["friction_utilization"], 1.0 + 1e-6)
            self.assertLessEqual(abs(rec["first_step"]["a_long"]),
                                 0.3 * 9.81 + 1e-6)


class TestController(unittest.TestCase):
    def test_closed_loop_logs_and_replay(self):
        ctxs = [_ctx(frame=i) for i in range(4)]
        a = CTRL.run_closed_loop(ctxs, 0, EgoState(0.0, 0.0, 10.0, 0.0), PARAMS,
                                 cfg={"exec_dt": 0.1}, predict_fn=lambda c: {},
                                 solve_fn=lambda c, p, eps: _result("warning"), seed=0)
        b = CTRL.run_closed_loop(ctxs, 0, EgoState(0.0, 0.0, 10.0, 0.0), PARAMS,
                                 cfg={"exec_dt": 0.1}, predict_fn=lambda c: {},
                                 solve_fn=lambda c, p, eps: _result("warning"), seed=0)
        self.assertEqual(a["replay_hash"], b["replay_hash"])
        self.assertEqual(a["guards"]["executed_steps_total"] if "executed_steps_total" in a["guards"] else
                         a["logs"]["executed_steps_total"], 4)
        for k in ("actual_collisions", "min_gap_m", "max_friction_utilization",
                  "max_jerk"):
            self.assertIn(k, a["logs"])
        self.assertTrue(all(r["executed_steps"] == 1 for r in a["records"]))
        self.assertIn("residual_risk", a["records"][0])


class TestExecutableLRP(unittest.TestCase):
    def test_last_success_and_isolation(self):
        scene = {"objects": [1, 2, 3]}
        h0 = EXL.scene_hash(scene)

        def probe(f):
            return {"success": f <= 5, "min_gap_m": 1.0}

        out = EXL.probe(10, list(range(10, -1, -1)), probe,
                        hash_fn=lambda: EXL.scene_hash(scene))
        self.assertEqual(out["executable_lrp"], 5)
        self.assertTrue(out["scene_restored"])
        self.assertEqual(EXL.scene_hash(scene), h0)
        self.assertFalse(out["aeb_rollback"])

    def test_failure_rolls_back(self):
        def probe(f):
            raise RuntimeError("probe failed")

        out = EXL.probe(8, [8, 7, 6], probe, hash_fn=lambda: "same")
        self.assertIsNone(out["executable_lrp"])
        self.assertEqual(out["status"], "failed")
        self.assertTrue(out["aeb_rollback"])

    def test_offline_ground_truth_label(self):
        out = EXL.probe(3, [3], lambda f: {"success": True, "min_gap_m": 1.0},
                        offline_ground_truth=True)
        self.assertEqual(out["mode"], "offline_ground_truth")
        self.assertIn("离线", out["offline_note"])


class TestASM(unittest.TestCase):
    def _rec(self, frame, aeb=False, util=0.5, gap=5.0):
        return {"frame": frame, "aeb": aeb, "friction_utilization": util,
                "min_gap_m": gap, "state_before": {"speed": 12.0}}

    def test_trigger_and_recover(self):
        a = ASM.ASM({"window": 10, "trigger_emergency": 3, "recover_clean": 5})
        out = None
        for f in range(3):
            out = a.update(self._rec(f, aeb=True, util=0.95, gap=1.5))
        self.assertTrue(out["active"])
        self.assertEqual(out["action"], "slow_down+increase_gap")
        self.assertLess(out["targets"]["speed_target"], 12.0)
        for f in range(3, 12):
            out = a.update(self._rec(f))
        self.assertFalse(out["active"])
        self.assertEqual(out["targets"]["speed_target"], None)

    def test_asm_does_not_touch_phase(self):
        a = ASM.ASM()
        rec = self._rec(0, aeb=True)
        rec["phase"] = "danger"
        a.update(rec)
        self.assertEqual(rec["phase"], "danger")


class TestRegistry(unittest.TestCase):
    def test_legacy_default_and_new_selection(self):
        self.assertEqual(REG.resolve(None), "legacy_apply_evasion")
        self.assertEqual(REG.resolve("multimodal_mpc_v1"), "multimodal_mpc_v1")
        self.assertEqual(REG.resolve("ac"), "multimodal_mpc_v1")
        self.assertTrue(REG.info("legacy_apply_evasion")["default"])
        with self.assertRaises(ValueError):
            REG.resolve("nope")


if __name__ == "__main__":
    unittest.main()


class TestPlantContinuity(unittest.TestCase):
    """执行器必须跨帧保持动作状态，而不是每帧从 t=0 重新 rollout。"""

    def test_full_brake_actually_decelerates(self):
        st = EgoState(x=0.0, z=0.0, speed=12.0, yaw=0.0)
        act = Action("b", "brake", a_long=7.75, y_lat=0.0, t_react=0.7)
        applied = []
        for _ in range(30):
            out = plant_step(st, act, 0.1, PARAMS)
            st = out["state"]
            applied.append(out["applied"]["a_long"])
        self.assertLess(st.speed, 1.0)
        self.assertTrue(any(a > 1.0 for a in applied))
        self.assertGreater(st.z, 10.0)

    def test_lateral_stops_at_target_and_yaw_returns(self):
        st = EgoState(x=0.0, z=0.0, speed=12.0, yaw=0.0)
        act = Action("s", "steer_left", a_long=0.0, y_lat=2.2, t_react=0.7)
        for _ in range(25):
            out = plant_step(st, act, 0.1, PARAMS)
            st = out["state"]
        self.assertAlmostEqual(st.x, 2.2, places=2)
        self.assertAlmostEqual(st.yaw, 0.0, places=2)
        self.assertGreater(st.z, 20.0)
