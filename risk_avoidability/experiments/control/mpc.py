# -*- coding: utf-8 -*-
"""多模态闭环 MPC（Stage 6）：每帧"预测→求解→选动作→只执行第一步"。

固定时序（禁止执行整条开环轨迹）：
  读取当前观测 → 历史多模态预测 → 已观测信息更新 KG →
  动作条件求解 → 机会约束下最小代价选动作 → **执行第一步** → 下一帧重规划。

与求解器模型一致性：候选动作、dt、坐标、车辆尺寸全部来自同一套参数；
执行器可用更细步长，差异写入 `model_mismatch`。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .plant import EgoState, friction_utilization, step as plant_step

MPC_VERSION = "multimodal-mpc/1.0.0"

DEFAULT_COST = {"safety": 1.0, "accel": 0.8, "jerk": 0.5, "lateral": 0.6,
                "lane": 0.4, "effort": 0.3, "a_cap": 8.0, "jerk_cap": 20.0}


def _hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()[:16]


def action_cost(action, risk, state: EgoState, prev_action, cfg: Dict[str, Any],
                lane_offset_m: Optional[float] = None) -> Dict[str, float]:
    c = dict(DEFAULT_COST)
    c.update(cfg or {})
    dt = max(1e-3, float(cfg.get("dt", 0.2))) if cfg else 0.2
    jerk = abs(float(action.a_long) - float(prev_action.a_long if prev_action else 0.0)) / dt
    parts = {
        "safety": float(c["safety"]) * float(risk.p_hit),
        "accel": float(c["accel"]) * abs(float(action.a_long)) / float(c["a_cap"]),
        "jerk": float(c["jerk"]) * min(1.0, jerk / float(c["jerk_cap"])),
        "lateral": float(c["lateral"]) * abs(float(action.y_lat)) / 3.5,
        "lane": float(c["lane"]) * abs(float(lane_offset_m or 0.0)) / 3.5,
        "effort": float(c["effort"]) * float(action.effort()),
    }
    parts["total"] = float(sum(parts.values()))
    return parts


def choose_action(result, epsilon: float, state: EgoState, prev_action,
                  cost_cfg: Optional[Dict[str, Any]] = None,
                  lane_offset_m: Optional[float] = None) -> Dict[str, Any]:
    """按相态与机会约束选动作；返回动作、AEB 标记、失败原因与代价。"""
    eps = float(epsilon)
    phase = str(getattr(result, "phase", "occurrence"))
    risks = list(getattr(result, "action_risks", []) or [])
    uc = [r for r in risks if r.action.set_name == "uc"]
    ue = [r for r in risks if r.action.set_name == "ue"]
    u0 = next((r for r in risks if r.action.set_name == "u0"), None)

    def _best(rs):
        if not rs:
            return None
        scored = [(action_cost(r.action, r, state, prev_action, cost_cfg, lane_offset_m), r)
                  for r in rs]
        return min(scored, key=lambda x: x[0]["total"])

    out = {"policy": "normal", "action": None, "risk": None, "aeb": False,
           "rollback_reason": None, "cost": None, "feasible": []}
    if phase == "impact":
        act = dataclasses.replace((ue[0].action if ue else (u0.action if u0 else None)),
                                  a_long=max(8.0, float((ue[0].action.a_long if ue else 8.0))),
                                  y_lat=0.0) if (ue or u0) else None
        out.update({"policy": "post_impact_stop", "action": act, "aeb": True,
                    "rollback_reason": "impact：稳方向、持续制动"})
        out["cost"] = None if act is None else action_cost(act, ue[0], state, prev_action,
                                                           cost_cfg, lane_offset_m)
        return out
    if phase == "occurrence":
        emergency = min(ue, key=lambda r: r.p_hit) if ue else None
        out.update({"policy": "minimum_damage_full_brake",
                    "action": (emergency.action if emergency else None),
                    "risk": emergency, "aeb": True,
                    "rollback_reason": "occurrence：紧急可避不可证，全力制动降低 Δv"})
        out["cost"] = None if emergency is None else action_cost(
            emergency.action, emergency, state, prev_action, cost_cfg, lane_offset_m)
        return out
    feasible = [r for r in uc if r.p_hit <= eps + 1e-12]
    if phase == "safe":
        keep = u0 or (min(uc, key=lambda r: r.cost) if uc else None)
        out.update({"policy": "normal_keep", "action": (keep.action if keep else None),
                    "risk": keep})
        out["cost"] = None if keep is None else action_cost(keep.action, keep, state,
                                                            prev_action, cost_cfg,
                                                            lane_offset_m)
        return out
    if phase == "warning":
        pick = _best(feasible)
        if pick is not None:
            out.update({"policy": "monitor_brake", "action": pick[1].action,
                        "risk": pick[1], "cost": pick[0]})
            return out
        keep = u0
        out.update({"policy": "monitor_only", "action": (keep.action if keep else None),
                    "risk": keep})
        return out
    # danger：优先 U_c 可行；否则 U_e 可行；都无 → 最低风险紧急 + AEB
    pick = _best(feasible)
    if pick is not None:
        out.update({"policy": "comfort_avoid", "action": pick[1].action,
                    "risk": pick[1], "cost": pick[0], "feasible": [r.action.action_id
                                                                   for r in feasible]})
        return out
    emerg_ok = [r for r in ue if r.p_hit <= eps + 1e-12]
    pick = _best(emerg_ok)
    if pick is not None:
        out.update({"policy": "emergency_avoid", "action": pick[1].action,
                    "risk": pick[1], "cost": pick[0]})
        return out
    emergency = min(ue, key=lambda r: r.p_hit) if ue else None
    out.update({"policy": "emergency_min_risk", "action": (emergency.action if emergency else None),
                "risk": emergency, "aeb": True,
                "rollback_reason": "no_chance_feasible：无动作满足 P_hit≤ε，回滚最低风险紧急动作+AEB"})
    out["cost"] = None if emergency is None else action_cost(emergency.action, emergency,
                                                             state, prev_action, cost_cfg,
                                                             lane_offset_m)
    return out


def _residual(res):
    """u_e* 下的残余风险上界（与 MPC 实际轨迹风险分开统计）。"""
    try:
        from ..outputs import residual as RES
        risk = getattr(res, "best_ue", None)
        if risk is None:
            return {"status": "unavailable", "reason": "no_best_ue"}
        return RES.residual_risk(risk)
    except Exception as exc:  # noqa: BLE001
        return {"status": "unavailable", "reason": repr(exc)}


def _replace_ego(ctx, state: EgoState, frame: int):
    tracks = {}
    for tid, tr in ctx.tracks.items():
        if int(tid) == int(ctx.ego_id):
            new = dict(tr)
            new[int(frame)] = dataclasses.replace(
                (tr.get(int(frame)) or next(iter(tr.values()))),
                frame=int(frame), timestamp=int(frame) / max(1e-9, float(ctx.fps)),
                position=(state.x, state.z),
                velocity=(math.sin(state.yaw) * state.speed,
                          math.cos(state.yaw) * state.speed),
                yaw=state.yaw, dimensions=state.dims)
            tracks[int(tid)] = new
        else:
            tracks[int(tid)] = tr
    return dataclasses.replace(ctx, frame=int(frame), tracks=tracks)


class MultimodalMPC:
    def __init__(self, ego_id: int, initial_state: EgoState, params: Dict[str, Any],
                 cfg: Optional[Dict[str, Any]] = None,
                 predict_fn: Optional[Callable[[Any], Dict[int, Any]]] = None,
                 solve_fn: Optional[Callable[[Any, Dict[int, Any], float], Any]] = None,
                 asm=None, fps: float = 10.0, seed: int = 0):
        self.ego_id = int(ego_id)
        self.state = initial_state
        self.params = dict(params or {})
        self.cfg = {"epsilon": 0.05, "model_dt": float(self.params.get("model_dt", 0.2)),
                    "exec_dt": 1.0 / float(fps), "delay_s": 0.0,
                    "cost": {}, "asm": True}
        self.cfg.update(cfg or {})
        self.predict_fn = predict_fn
        self.solve_fn = solve_fn
        self.asm = asm
        self.fps = float(fps)
        self.seed = int(seed)
        self.prev_action = None
        self.records: List[Dict[str, Any]] = []
        self._rng = np.random.RandomState(int(seed))

    def step(self, ctx, frame: Optional[int] = None) -> Dict[str, Any]:
        f = int(frame if frame is not None else ctx.frame)
        if hasattr(ctx, "future_ground_truth") or hasattr(ctx, "future"):
            raise ValueError("MPC 只接受在线上下文（禁止未来真值）")
        ctx2 = _replace_ego(ctx, self.state, f)
        preds = self.predict_fn(ctx2) if self.predict_fn else {}
        res = self.solve_fn(ctx2, preds or {}, float(self.cfg["epsilon"])) if self.solve_fn else None
        if res is None:
            raise ValueError("MPC 缺少求解器结果")
        pick = choose_action(res, float(self.cfg["epsilon"]), self.state,
                             self.prev_action, self.cfg.get("cost"))
        action = pick["action"]
        # ASM 反馈：上一帧已触发降速/增大跟车距离时，若本帧选的还是保持/滑行，
        # 在满足机会约束的候选里改选一个舒适制动，下一帧继续滚动重规划。
        asm_targets = (getattr(self.asm, "last_targets", {}) if self.asm is not None
                       else {})
        speed_target = asm_targets.get("speed_target")
        if (self.asm is not None and bool(self.cfg.get("asm", True))
                and getattr(self.asm, "active", False)
                and speed_target is not None
                and float(self.state.speed) > float(speed_target)
                and (action is None or float(action.a_long) <= 1e-6)):
            cands = [r for r in (getattr(res, "action_risks", []) or [])
                     if float(r.action.a_long) > 1e-6
                     and r.action.set_name in ("uc", "ue")
                     and float(r.p_hit) <= float(self.cfg["epsilon"]) + 1e-12]
            if cands:
                cands.sort(key=lambda r: float(r.cost))
                pick = dict(pick)
                pick.update({"policy": "asm_slow_down", "action": cands[0].action,
                             "risk": cands[0], "aeb": False})
                action = cands[0].action
        before = self.state
        if action is not None:
            ex = plant_step(self.state, action, float(self.cfg["exec_dt"]),
                            dict(self.params, model_dt=float(self.cfg["model_dt"])),
                            delay_s=float(self.cfg.get("delay_s", 0.0)),
                            prev_action=self.prev_action)
            self.state = ex["state"]
            applied = ex["applied"]
            violations = ex["violations"]
            mismatch = ex["model_mismatch"]
        else:
            applied, violations, mismatch = {}, ["no_action"], None
        self.prev_action = action
        record = {"frame": f, "phase": getattr(res, "phase", None),
                  "policy": pick["policy"], "action": None if action is None else action.to_dict(),
                  "chosen_action_id": None if action is None else action.action_id,
                  "cost": pick["cost"],
                  "candidate_risks": [{"action_id": r.action.action_id,
                                       "p_hit": round(float(r.p_hit), 6),
                                       "cost": round(float(r.cost), 6),
                                       "set": r.action.set_name,
                                       "reject_reason": r.reject_reason}
                                      for r in (getattr(res, "action_risks", []) or [])],
                  "first_step": applied, "exec_status": ("ok" if not violations else "violation"),
                  "violations": violations, "model_mismatch": mismatch,
                  "executed_steps": 1, "replan": True,
                  "state_before": before.to_dict(), "state_after": self.state.to_dict(),
                  "aeb": bool(pick["aeb"]), "rollback_reason": pick["rollback_reason"],
                  "asm_feedback": bool(pick.get("policy") == "asm_slow_down"),
                  "epsilon": float(self.cfg["epsilon"]),
                  "lrp": {"p10": None, "p50": None, "p90": None,
                          "execution_quantile": "p10"},
                  "friction_utilization": applied.get("friction_utilization"),
                  "pred_agents": sorted([int(k) for k in (preds or {})]),
                  "solver_version": getattr(res, "solver_version", None),
                  "residual_risk": _residual(res),
                  "source": "closed_loop_first_step_only"}
        if self.asm is not None and bool(self.cfg.get("asm", True)):
            record["asm"] = self.asm.update(record)
        self.records.append(record)
        return record

    def run(self, contexts: Sequence[Any], frames: Optional[Sequence[int]] = None
            ) -> Dict[str, Any]:
        recs = []
        for i, ctx in enumerate(contexts):
            f = int(frames[i]) if frames is not None else int(ctx.frame)
            recs.append(self.step(ctx, f))
        core = [{k: v for k, v in r.items() if k != "timing"} for r in recs]
        replay = _hash({"records": core, "seed": self.seed, "cfg": self.cfg,
                        "params": {k: v for k, v in self.params.items()
                                   if isinstance(v, (int, float, str, bool))}})
        return {"schema_version": MPC_VERSION, "controller": "multimodal_mpc_v1",
                "records": recs, "replay_hash": replay,
                "guards": {"first_step_only": all(r["executed_steps"] == 1 for r in recs),
                           "replan_each_frame": all(r["replan"] for r in recs),
                           "future_leak": False},
                "logs": {"min_gap_m": min([r.get("min_gap_m") or 0.0 for r in recs], default=None),
                         "max_friction_utilization": max(
                             [r.get("friction_utilization") or 0.0 for r in recs], default=0.0),
                         "violations": sum(len(r["violations"]) for r in recs)}}
