# -*- coding: utf-8 -*-
"""闭环控制编排（Stage 6）：MPC + ASM + 每帧日志（间距/碰撞/jerk/附着利用率）。

每帧顺序固定；执行状态由 `plant` 推进；下一帧用**执行后的状态**重新规划。
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .asm import ASM
from .mpc import MPC_VERSION, MultimodalMPC, _hash

CONTROLLER_VERSION = "closed-loop-controller/1.0.0"


def _min_gap_and_collision(ctx, state) -> Dict[str, Any]:
    """当前帧 ego（执行后状态）与其它参与者的最小净距/OBB 接触。"""
    from ..solver.primitives import pose_from_xz_yaw, obb_gap
    import phase_zones as PZ
    ego_pose = pose_from_xz_yaw(state.x, state.z, state.yaw)
    min_gap = None
    collided = []
    for tid, tr in ctx.tracks.items():
        if int(tid) == int(ctx.ego_id):
            continue
        st = tr.get(int(ctx.frame))
        if st is None:
            continue
        try:
            from lrp_forecast import State, gap_between
        except Exception:  # noqa: BLE001
            State = None
        gap = obb_gap((state.x, state.z), float(state.yaw), state.dims,
                      st.position, float(st.yaw), st.dimensions)
        min_gap = gap if min_gap is None else min(min_gap, gap)
        try:
            other_pose = pose_from_xz_yaw(st.position[0], st.position[1], st.yaw)
            if PZ._contact_pred(ego_pose, list(state.dims), other_pose,
                                list(st.dimensions)):
                collided.append(int(tid))
        except Exception:  # noqa: BLE001
            pass
    return {"min_gap_m": None if min_gap is None else round(float(min_gap), 4),
            "collisions": collided, "collision": bool(collided)}


def run_closed_loop(contexts: Sequence[Any], ego_id: int, initial_state,
                    params: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None,
                    predict_fn: Optional[Callable] = None,
                    solve_fn: Optional[Callable] = None,
                    asm_cfg: Optional[Dict[str, Any]] = None,
                    frames: Optional[Sequence[int]] = None,
                    seed: int = 0) -> Dict[str, Any]:
    fps = float(getattr(contexts[0], "fps", 10.0)) if contexts else 10.0
    asm = ASM(asm_cfg)
    mpc = MultimodalMPC(ego_id=ego_id, initial_state=initial_state, params=params,
                        cfg=cfg, predict_fn=predict_fn, solve_fn=solve_fn,
                        asm=asm, fps=fps, seed=int(seed))
    out = mpc.run(contexts, frames=frames)
    for rec, ctx in zip(out["records"], contexts):
        info = _min_gap_and_collision(ctx, _state_from(rec["state_after"]))
        rec.update(info)
    logs = {
        "actual_collisions": sum(1 for r in out["records"] if r.get("collision")),
        "min_gap_m": min([r["min_gap_m"] for r in out["records"]
                          if r.get("min_gap_m") is not None], default=None),
        "max_friction_utilization": max(
            [r.get("friction_utilization") or 0.0 for r in out["records"]], default=0.0),
        "max_jerk": max([(r.get("first_step") or {}).get("jerk") or 0.0
                         for r in out["records"]], default=0.0),
        "max_abs_accel": max([abs((r.get("first_step") or {}).get("a_long") or 0.0)
                              for r in out["records"]], default=0.0),
        "executed_steps_total": sum(int(r.get("executed_steps") or 0) for r in out["records"]),
    }
    replay = _hash({"records": [{k: v for k, v in r.items() if k != "timing"}
                                for r in out["records"]],
                    "seed": int(seed), "asm_events": asm.events})
    return {"schema_version": CONTROLLER_VERSION, "controller": "multimodal_mpc_v1",
            "mpc_version": MPC_VERSION, "records": out["records"],
            "guards": out["guards"], "logs": logs, "replay_hash": replay,
            "asm": {"active": asm.active, "events": asm.events,
                    "targets": asm.last_targets},
            "note": ("残余风险取 u_e* 上界（每帧 residual_risk）；实际碰撞/间距由本文件单独统计，"
                     "两者不互相替代")}


def _state_from(d: Dict[str, Any]):
    from .plant import EgoState
    return EgoState(x=float(d["x"]), z=float(d["z"]), speed=float(d["speed"]),
                    yaw=float(d["yaw"]), a_long=float(d.get("a_long", 0.0)),
                    a_lat=float(d.get("a_lat", 0.0)),
                    dims=tuple(float(v) for v in d.get("dims", (2.0, 1.6, 4.5))),
                    action_id=d.get("action_id"),
                    action_elapsed=float(d.get("action_elapsed", 0.0)),
                    lateral_done=float(d.get("lateral_done", 0.0)),
                    action_yaw=(None if d.get("action_yaw") is None
                                else float(d.get("action_yaw"))))
