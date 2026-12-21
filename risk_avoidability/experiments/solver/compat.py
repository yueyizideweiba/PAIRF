# -*- coding: utf-8 -*-
"""兼容适配（Stage 3）：旧 `avoid_solver.solve_pair` / `phase_zones` 入口保持原样，
新结果带版本，二者**不互相伪造转换**。

原则
----
* 旧字段（p_hit0/p_c/p_e/kappa）继续由**旧求解器实际算出**，不是从 A_c/A_e 反推；
* 新结果（AvoidabilityResult）带 `solver_version`，与旧字段并存；
* `A_c/A_e → p_c/κ` 不存在无损映射（定义不同），`legacy_view()` 明确返回不可映射，
  需要旧字段的调用方必须走 legacy 路径。
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..scene_contract import MapData, OcclusionSpec, OnlineContext, TrackState
from . import action_conditioned_solver as ACS
from .types import AvoidabilityResult

COMPAT_VERSION = "solver-compat/1.0.0"
LEGACY_ZONE_NAMES = ("impact", "safe", "warning", "danger", "occurrence")


def solve_pair_legacy(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, params):
    """直接调用旧求解器（与 `phase_zones._analyze_pair_v2` 同一路径）。"""
    import avoid_solver as A
    import mode_set as M
    import phase_zones as P
    p = dict(P.PHASE_PARAMS_DEFAULT)
    p["legacy_mode"] = False
    p.update({k: v for k, v in (params or {}).items() if v is not None})
    modes, diag = M.build_modes(P._pair_params(p, dims_b),
                                P._modes_context(pa, pb, va, vb, p))
    res = A.solve_pair(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, p,
                       modes=modes, precomputed=None)
    return {"p_hit0": float(res.p_hit0), "p_c": float(res.p_c), "p_e": float(res.p_e),
            "kappa": float(res.kappa), "worst_mode": res.worst_mode,
            "source": "legacy_pairwise_v1", "mode_source": diag.get("source")}


def legacy_view(result: AvoidabilityResult) -> Dict[str, Any]:
    """新结果 → 旧字段：**不可无损映射**，返回原因而不是伪造数字。"""
    return {"available": False,
            "reason": "A_c/A_e 与 p_c/κ 定义不同（同一动作跨假设最小化 vs 逐模态成功质量），"
                      "不存在无损映射；需要旧字段请调用 legacy 路径",
            "action_conditioned_version": result.solver_version}


def build_pair_context(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b,
                       fps: float = 10.0, frame: int = 0) -> OnlineContext:
    """把一对参与者包成最小 OnlineContext（只含当前帧），供兼容求解使用。"""
    def _mk(tid, pose, vel, acc, dims, cls):
        return TrackState(track_id=tid, frame=frame, timestamp=frame / fps,
                          position=(float(pose[0, 3]), float(pose[2, 3])),
                          velocity=(float(vel[0]), float(vel[2])),
                          acceleration=(float(acc[0]), float(acc[2])),
                          yaw=float(np.arctan2(float(pose[0, 2]), float(pose[2, 2]))),
                          dimensions=(float(dims[0]), float(dims[1]), float(dims[2])),
                          cls=str(cls))
    tracks = {1: {frame: _mk(1, np.asarray(pa, float), va, aa, dims_a, "vehicle")},
              2: {frame: _mk(2, np.asarray(pb, float), vb, ab, dims_b, class_b)}}
    return OnlineContext(dataset="pair", recording_id=0, fps=fps, ego_id=1,
                         frame=frame, history_frames=(frame,), tracks=tracks,
                         track_ids=(1, 2), map=MapData(), occlusion=OcclusionSpec(),
                         provenance={"compat_version": COMPAT_VERSION})


def _degenerate_batch(agent_state: TrackState, horizon_s: float, dt: float):
    """用匀速外推造一个**退化**模态（单样本 0/1），明确标注 degenerate。"""
    from ..prediction.predictor import PredictionBatch, TrajectoryMode
    n = int(max(1, round(horizon_s / dt)))
    px, pz = agent_state.position
    vx, vz = agent_state.velocity
    xy = [[px + vx * (i + 1) * dt, pz + vz * (i + 1) * dt] for i in range(n)]
    return PredictionBatch(
        model_type="degenerate_cv", checkpoint_id=None, calibration_id=None,
        dataset="pair", recording_id=0, ego_id=int(agent_state.track_id),
        frame=int(agent_state.frame), horizon_s=float(horizon_s), dt=float(dt), k=1,
        coordinate_transform={"origin": [px, pz], "yaw": float(agent_state.yaw),
                              "scale_m": 1.0, "frame": "world_xz"},
        modes=[TrajectoryMode(mode_id=0, xy=xy, prob=1.0, sigma_m=0.0,
                              source="degenerate_cv")],
        p_unknown=0.0,
        warnings=["退化单模态：h_k∈{0,1}，不能代表分布内碰撞比例"])


def solve_pair_both(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b,
                    params: Optional[Dict[str, Any]] = None,
                    horizon_s: float = 4.0, dt: float = 0.1,
                    epsilon: float = 0.05, samples_per_mode: int = 1
                    ) -> Dict[str, Any]:
    """同时给出旧字段与新结果；两者各自计算、互不换算。"""
    params = dict(params or {})
    legacy = solve_pair_legacy(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, params)
    ctx = build_pair_context(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b)
    other = ctx.tracks[2][ctx.frame]
    batch = _degenerate_batch(other, horizon_s, dt)
    res = ACS.solve(ctx, {2: batch}, params, horizon_s=horizon_s, dt=dt,
                    epsilon=epsilon, samples_per_mode=samples_per_mode,
                    min_samples=1)   # 兼容路径只有一条退化假设，样本量门槛交给调用方
    return {"compat_version": COMPAT_VERSION,
            "legacy": legacy,
            "action_conditioned": res.to_dict(),
            "zone": res.phase,
            "mapping": "none_lossless_not_possible",
            "note": "旧字段由旧求解器实际计算；新结果为独立定义，未互相换算"}


def phase_label(result: AvoidabilityResult) -> str:
    if result.phase not in LEGACY_ZONE_NAMES:
        raise ValueError("非法相态 %r" % result.phase)
    return result.phase
