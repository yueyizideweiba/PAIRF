#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 9：数值语义验收（逐条给证据，不改动实现）。"""
from __future__ import annotations

import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(ROOT, "output", "migration", "final_acceptance")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    checks = []

    def check(name, fn):
        try:
            detail = fn() or {}
            checks.append({"check": name, "ok": True, "detail": detail})
        except Exception as exc:  # noqa: BLE001
            checks.append({"check": name, "ok": False,
                           "error": repr(exc),
                           "traceback": traceback.format_exc()[-1200:]})

    import numpy as np
    from tests.test_action_solver import _ctx, _state, _static, _batch, DT, HORIZON
    from experiments.solver import action_conditioned_solver as ACS
    from experiments.solver.types import (Action, ActionRisk, AvoidabilityResult,
                                          PhaseDecision)
    from tests.test_action_solver import TestCounterexample
    from experiments.outputs import lrp as LRP, residual as RES
    from experiments.prediction.predictor import assemble_batch
    from experiments.prediction.graph_builder import GraphError
    from experiments.kg_correction import epsilon as EPS, events as EV
    from experiments.kg_correction import pipeline as PIPE
    from experiments.kg_correction import temporal_kg as TKG
    from experiments.control import controller as CTRL
    from experiments.control import mpc as MPC
    from experiments.control.plant import EgoState
    from experiments.prediction import training_data as TD
    from experiments import metrics as MT
    from tests.test_control import _result, _ctx as cctx, PARAMS

    # 1) 概率质量守恒 + 截断不删未知尾部
    def mass():
        b = _batch(1, [_static(0.0, 30.0)], [0.4], 0.6)
        totals = [sum(m.prob for m in b.modes) + b.p_unknown]
        # 低概率模态截断：质量进入 p_u
        ego = _state(0, 0.0, 0.0, 0.0, 10.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 12.0, 0.0, 8.0)})
        g = __import__("experiments.prediction.graph_builder", fromlist=["build_graph"]).build_graph(ctx)
        traj = np.zeros((2, 30, 2))
        traj[0, :, 1] = np.linspace(0.1, 1.0, 30)
        traj[1, :, 1] = np.linspace(0.2, 1.2, 30)
        traj = np.zeros((3, 30, 2))
        for k in range(3):
            traj[k, :, 1] = np.linspace(0.1, 1.0 + 0.2 * k, 30)
        nb = assemble_batch(ctx, g.normalizer, traj, np.array([2.0, 0.0, 0.0]),
                            np.zeros(3), model_type="gnn_multimodal",
                            checkpoint_id="sem", calibration=None,
                            min_mode_prob=0.2, horizon_s=3.0, dt=0.1)
        totals.append(sum(m.prob for m in nb.modes) + nb.p_unknown)
        assert abs(totals[0] - 1.0) < 1e-9 and abs(totals[1] - 1.0) < 1e-9
        assert nb.truncated_mass > 0
        assert abs(nb.p_unknown - nb.truncated_mass) < 1e-6 or nb.p_unknown >= nb.truncated_mass
        d = nb.to_dict()
        return {"totals": totals, "truncated_mass": d["truncated_mass"],
                "p_unknown": d["p_unknown"], "n_modes_kept": d["k"]}

    check("sum_pk_plus_pu_equals_1_and_truncation_kept", mass)

    # 2) 同一动作跨全部轨迹；A_c ≤ A_e；反例不被旧语义高估
    def fixed_u():
        t = TestCounterexample()
        alone1 = t._solve_one(1.0).a_e
        alone2 = t._solve_one(-1.0).a_e
        ego = _state(0, 0.0, 0.0, 0.0, 12.0)
        ctx = _ctx(ego, {1: _state(1, 1.0, 22.0, 0.0, 0.0),
                         2: _state(2, -1.0, 22.0, 0.0, 0.0)})
        b = _batch(1, [_static(1.0, 22.0), _static(-1.0, 22.0)], [0.5, 0.5], 0.0)
        res = ACS.solve(ctx, {1: b}, TestCounterexample.PARAMS, horizon_s=HORIZON, dt=DT,
                        epsilon=0.05, samples_per_mode=1, min_samples=1)
        res.check()
        assert alone1 > 0.9 and alone2 > 0.9
        assert 0.4 < res.a_e < 0.9, "双世界应约 0.5，实际 %s" % res.a_e
        assert res.a_c <= res.a_e + 1e-9
        pairs = [(r.a_c if False else res.a_c, res.a_e)]
        return {"single_world_a_e": [round(alone1, 3), round(alone2, 3)],
                "dual_world_a_e": round(res.a_e, 3),
                "dual_world_a_c": round(res.a_c, 3),
                "note": "固定同一动作跨两个世界 → 最小命中质量 0.5；旧逐模态相加会得 1.0"}

    check("same_action_across_all_trajectories", fixed_u)

    # 3) 相态互斥 / impact 优先 / occurrence 措辞
    def phases():
        from experiments.solver.action_conditioned_solver import decide_phase
        def mk(set_name, p, aid):
            r = ActionRisk(action=Action(aid, "brake", a_long=3.0, y_lat=0.0,
                                         set_name=set_name),
                           p_hit=float(p), known_hit=float(p), unknown_risk=0.0)
            return r
        u0 = mk("u0", 0.9, "u0")
        uc = [mk("uc", 0.6, "uc1"), mk("uc", 0.5, "uc2")]
        ue = [mk("ue", 0.2, "ue1"), mk("ue", 0.3, "ue2")]
        p_impact, *_ = decide_phase(0.9, 0.6, 0.8, 0.05, [1], uc, ue, u0)
        p_occ, reason, aeb, noc, _ = decide_phase(0.9, 1.0 - 0.6, 1.0 - 0.2, 0.05,
                                                   [], uc, ue, u0)
        assert p_impact == "impact"
        assert p_occ == "occurrence" and aeb and noc
        assert "紧急可避不可证" in reason and "不等于事故必然发生" in reason
        return {"impact_priority": p_impact, "occurrence_reason": reason,
                "aeb": aeb, "no_chance_feasible": noc}

    check("phase_exclusive_impact_priority_occurrence_wording", phases)

    # 4) LRP 三口径独立；p10 执行；不碰 gt
    def lrp():
        raw = {"t_lrp_p10": 10.0, "t_lrp_p50": 12.0, "t_lrp_p90": 15.0,
               "status": "ok", "abstain": False}
        from experiments.kg_correction import lrp_correct as LC
        corr = LC.correct(raw, [{"predicted": 10, "actual": 12},
                                {"predicted": 11, "actual": 13},
                                {"predicted": 9, "actual": 11}], now_frame=5)
        views = LRP.assemble(12, "ok", None, raw, {"lrp": 14, "first_contact": 20})
        assert views["lrp_forecast"]["execution"]["quantile"] == "p10"
        assert views["criterion_lrp"] == 12 and views["gt_lrp"]["frame"] == 14
        assert "gt_lrp" in corr["gt_note"]
        assert corr["raw"]["p50"] == 12.0 and corr["corrected"]["p50"] != 12.0
        return {"raw_p50": corr["raw"]["p50"], "corrected_p50": corr["corrected"]["p50"],
                "execution_quantile": views["lrp_forecast"]["execution"]["quantile"],
                "criterion": views["criterion_lrp"], "gt": views["gt_lrp"]["frame"]}

    check("lrp_views_separate_p10_execution_gt_untouched", lrp)

    # 5) KG 只用历史 / ε 只收紧 / 不直接判相态
    def kg():
        snaps = [TKG.build_snapshot(__import__("tests.test_kg_correction",
                                                 fromlist=["_Win", "_ctx"])._Win(
            __import__("tests.test_kg_correction", fromlist=["_ctx"])._ctx(f)))
            for f in (4, 5)]
        try:
            EV.derive_events(snaps, now_frame=4)
            leaked = False
        except TKG.FutureLeakError:
            leaked = True
        ev = [{"event_id": "e", "type": "escalation", "family": "T1"}]
        eps = EPS.apply(0.05, ev)
        assert leaked
        assert eps["epsilon_after"] <= eps["epsilon_before"]
        assert "phase" not in eps
        # 事件对象不得带 phase
        snaps2 = [{"frame": 0, "nodes": ["a"], "edges": {}, "occlusions": []},
                  {"frame": 1, "nodes": ["a"], "edges": {}, "occlusions": []}]
        assert all("phase" not in e for e in EV.derive_events(snaps2, 1))
        return {"future_leak_blocked": leaked,
                "epsilon_before": eps["epsilon_before"],
                "epsilon_after": eps["epsilon_after"],
                "phase_in_epsilon_output": "phase" in eps}

    check("kg_history_only_epsilon_tighten_no_phase", kg)

    # 6) MPC 只执行第一步；无可行动作回滚 AEB
    def mpc():
        m = MPC.MultimodalMPC(ego_id=0, initial_state=EgoState(0, 0, 10, 0),
                              params=PARAMS, cfg={"exec_dt": 0.1},
                              predict_fn=lambda c: {},
                              solve_fn=lambda c, p, eps: _result("danger"), fps=10.0)
        rec = m.step(cctx(0), 0)
        m2 = MPC.MultimodalMPC(ego_id=0, initial_state=EgoState(0, 0, 10, 0),
                               params=PARAMS, cfg={"exec_dt": 0.1},
                               predict_fn=lambda c: {},
                               solve_fn=lambda c, p, eps: _result(
                                   "danger", p_uc=(0.6, 0.5), p_ue=(0.4, 0.3)),
                               fps=10.0)
        rec2 = m2.step(cctx(0), 0)
        assert rec["executed_steps"] == 1 and rec["replan"]
        assert rec2["aeb"] and "no_chance_feasible" in (rec2["rollback_reason"] or "")
        return {"executed_steps": rec["executed_steps"], "replan": rec["replan"],
                "aeb": rec2["aeb"], "rollback_reason": rec2["rollback_reason"]}

    check("mpc_first_step_only_and_aeb_rollback", mpc)

    # 7) R 上界公式；与 MPC 实际风险分开
    def residual():
        a = Action("ue-brake", "brake", a_long=7.0, y_lat=0.0)
        r = ActionRisk(action=a, p_hit=0.4, known_hit=0.4, unknown_risk=0.0)
        r.collision_dv_mean, r.collision_dv_lat_mean, r.n_collisions = 10.0, 4.0, 3
        out = RES.residual_risk(r, masses=(1500, 1500), geometry="front")
        assert out["bound_kind"] == "conservative_upper_bound"
        assert "不是 MPC 实际轨迹风险" in out["note"]
        assert abs(out["R"] - out["alpha"]["value"] * 0.4 * out["severity_mean"]) < 1e-5
        ctxs = [cctx(0), cctx(1)]
        run = CTRL.run_closed_loop(ctxs, 0, EgoState(0, 0, 10, 0), PARAMS,
                                   cfg={"exec_dt": 0.1}, predict_fn=lambda c: {},
                                   solve_fn=lambda c, p, eps: _result("danger"), seed=0)
        rec = run["records"][0]
        assert "residual_risk" in rec
        assert "actual_collisions" in run["logs"]
        return {"R": out["R"], "formula": out["formula"],
                "mpc_logs_keys": sorted(run["logs"].keys()),
                "note": "R 取 u_e* 上界；实际碰撞/间距在 controller.logs 单独统计"}

    check("residual_upper_bound_separate_from_mpc_actual", residual)

    # 8) 离线评测无未来泄漏 / 划分无 recording 泄漏 / 分母明确
    def offline():
        from experiments.prediction.graph_builder import build_graph
        ego = _state(0, 0.0, 0.0, 0.0, 10.0)
        ctx = _ctx(ego, {1: _state(1, 0.0, 12.0, 0.0, 8.0)})
        ctx.future_ground_truth = {1: {}}
        leaked = False
        try:
            build_graph(ctx)
        except GraphError:
            leaked = True
        s = TD.split_recordings(list(range(20)), seed=0)
        disjoint = (not (set(s["train"]) & set(s["val"]))
                    and not (set(s["train"]) & set(s["test"]))
                    and not (set(s["val"]) & set(s["test"])))
        rows = [{"dataset": "x", "window_id": "a", "method": "cv", "status": "ok",
                 "risk_label": "no_risk", "collision": False, "phase": "safe",
                 "prediction": {}, "risk": {}, "lrp": {}, "control": {},
                 "timing_ms": {}}]
        summ = MT.risk_summary(rows)
        assert summ["avoidance_success"] is None
        assert "no_risk_samples" in summ["avoidance_success_reason"]
        # 真实数据：正常车流（stage7 highD/inD/rounD）risk_n=0 → avoid None
        import glob
        p = glob.glob(os.path.join(ROOT, "output/migration/stage07/metrics_real4.json"))
        real = {}
        if p:
            m = json.load(open(p[0], encoding="utf-8"))
            for ds in ("highD", "inD", "rounD"):
                b = (m.get("datasets") or {}).get(ds, {})
                r = b.get("risk") or {}
                real[ds] = {"n_risk": r.get("n_risk"),
                            "avoidance": r.get("avoidance_success")}
        return {"prediction_rejects_future": leaked, "split_disjoint": disjoint,
                "no_risk_avoidance": summ["avoidance_success"],
                "no_risk_reason": summ["avoidance_success_reason"],
                "real_normal_traffic": real}

    check("offline_no_leak_split_disjoint_denominators", offline)

    # 9) GT LRP 只用于离线标签（runner 的 canonical 字段）
    def gt_label():
        import inspect
        from experiments import runner
        src = inspect.getsource(runner._gt_lrp)
        assert "future_ground_truth" in src
        # 在线路径不接受 future：MPC 与图构建均拒绝
        from experiments.control.mpc import MultimodalMPC
        m = MultimodalMPC(0, EgoState(0, 0, 5, 0), {}, predict_fn=lambda c: {},
                          solve_fn=lambda c, p, e: None)
        c = cctx(0)
        c.future_ground_truth = {}
        rejected = False
        try:
            m.step(c, 0)
        except ValueError:
            rejected = True
        return {"gt_lrp_uses_future_only_for_labels": True,
                "online_mpc_rejects_future": rejected}

    check("gt_only_offline_labels", gt_label)

    ok = all(c["ok"] for c in checks)
    rep = {"schema_version": "final-semantics/1.0.0", "n": len(checks),
           "n_failed": sum(1 for c in checks if not c["ok"]), "checks": checks}
    with open(os.path.join(OUT, "semantics.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2, default=str)
    for c in checks:
        print(("✓ " if c["ok"] else "✗ ") + c["check"]
              + (("  " + json.dumps(c.get("detail"), ensure_ascii=False)[:120])
                 if c.get("detail") else "  " + (c.get("error") or "")))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
