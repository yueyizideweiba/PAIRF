# -*- coding: utf-8 -*-
"""空间输出（Stage 4）：在候选 ego 位置/状态上调用**同一个**动作条件求解器。

    A_q(x) = 1 − min_{u∈U_q} P_hit(x, u),   q ∈ {c, e}
    Ω_q = { x | min_{u∈U_q} P_hit(x,u) ≤ ε }      （概率可规避集）
    危险包络 = 补集 Ω_e^c

三种产物分开存
--------------
* `risk_field`：P_hit（概率风险场）；
* `avoidability_c/e`：A_c/A_e（可规避度场）；
* `danger_envelope`：Ω_e 的补集掩码 + 等值线。
不允许把三者压成一个 intensity。

成本：每格一次完整求解（动作集 × 假设 × 样本）。默认 `res_m=6, half_m=12`（5×5=25 格），
`cells_over_budget` 时按步长降采样并标 `degraded`。
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..scene_contract import MapData, OcclusionSpec, OnlineContext
from ..solver import action_conditioned_solver as ACS


def _max_filter(a: np.ndarray, radius: int) -> np.ndarray:
    """方形结构元的 max 滤波（不依赖 scipy）。"""
    r = int(max(0, radius))
    if r <= 0:
        return a
    pad = np.pad(a, r, mode="edge")
    out = a.copy()
    for dj in range(-r, r + 1):
        for di in range(-r, r + 1):
            out = np.maximum(out, pad[r + dj:r + dj + a.shape[0],
                                       r + di:r + di + a.shape[1]])
    return out


def _prediction_sigma_m(predictions: Dict[int, Any]) -> float:
    vals = []
    for b in (predictions or {}).values():
        for m in getattr(b, "modes", []) or []:
            try:
                vals.append(float(m.sigma_m))
            except Exception:  # noqa: BLE001
                continue
    return float(max(vals)) if vals else 0.0


ENVELOPE_VERSION = "prediction-envelope/1.0.0"


def prediction_envelope(predictions: Dict[int, Any]) -> Dict[str, Any]:
    """跨模态/跨参与者取 95% 椭圆包络（最大主半轴决定保守程度）。

    有 `cov_profile`（逐步对角协方差）时取整条时域的最大主轴，而不是只取末步；
    没有协方差头时退化为各向同性圆（major=minor=1.96σ）。
    """
    best = None
    for b in (predictions or {}).values():
        for m in getattr(b, "modes", []) or []:
            try:
                cand = []
                if hasattr(m, "cov_axes_95"):
                    ax = m.cov_axes_95()
                    cand.append((float(ax["major_m"]), float(ax["minor_m"]),
                                 float(ax["angle_rad"]), str(ax["source"])))
                prof = (((getattr(m, "meta", {}) or {}).get("cov_profile") or {})
                        .get("cov") or [])
                for row in prof:
                    xx, xz, zz = float(row[0]), float(row[1]), float(row[2])
                    tr, det = xx + zz, max(0.0, xx * zz - xz * xz)
                    disc = max(0.0, tr * tr / 4.0 - det)
                    l1 = tr / 2.0 + math.sqrt(disc)
                    l2 = max(0.0, tr / 2.0 - math.sqrt(disc))
                    ang = (0.5 * math.atan2(2.0 * xz, xx - zz) if abs(xz) > 1e-12
                           else (0.0 if xx >= zz else math.pi / 2.0))
                    cand.append((1.96 * math.sqrt(l1), 1.96 * math.sqrt(l2),
                                 float(ang), "cov_profile"))
            except Exception:  # noqa: BLE001
                continue
            for c in cand:
                if best is None or c[0] > best[0]:
                    best = c
    if best is None:
        return {"schema_version": ENVELOPE_VERSION, "major_m": 0.0, "minor_m": 0.0,
                "angle_rad": 0.0, "source": "none"}
    return {"schema_version": ENVELOPE_VERSION, "major_m": float(best[0]),
            "minor_m": float(best[1]), "angle_rad": float(best[2]),
            "source": best[3],
            "note": "最坏模态 × 时域最大主轴的 95% 椭圆（1.96σ）"}


def _ellipse_kernel(a_cells: float, b_cells: float, angle: float) -> np.ndarray:
    a = max(0.5, float(a_cells))
    b = max(0.5, float(b_cells))
    r = int(math.ceil(max(a, b)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    ca, sa = math.cos(float(angle)), math.sin(float(angle))
    u = xx * ca + yy * sa
    v = -xx * sa + yy * ca
    return ((u / a) ** 2 + (v / b) ** 2) <= 1.0


def _dilate_max(a: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """用椭圆结构元做 max 膨胀（不依赖 scipy）。"""
    r = int(kernel.shape[0] // 2)
    if r <= 0:
        return a
    pad = np.pad(a, r, mode="edge")
    out = a.copy()
    for dj in range(-r, r + 1):
        for di in range(-r, r + 1):
            if not bool(kernel[dj + r, di + r]):
                continue
            out = np.maximum(out, pad[r + dj:r + dj + a.shape[0],
                                      r + di:r + di + a.shape[1]])
    return out

SPATIAL_VERSION = "spatial-avoidability/1.0.0"


def _shift_ctx(ctx: OnlineContext, dx: float, dz: float) -> OnlineContext:
    """把 ego 的当前帧位姿平移到 (x+dx, z+dz)，其余参与者不动。"""
    tracks = {}
    for tid, tr in ctx.tracks.items():
        if int(tid) == int(ctx.ego_id):
            new = {}
            for f, st in tr.items():
                if f == ctx.frame:
                    new[f] = type(st)(track_id=st.track_id, frame=st.frame,
                                      timestamp=st.timestamp,
                                      position=(st.position[0] + dx, st.position[1] + dz),
                                      velocity=st.velocity, acceleration=st.acceleration,
                                      yaw=st.yaw, dimensions=st.dimensions, cls=st.cls)
                else:
                    new[f] = st
            tracks[int(tid)] = new
        else:
            tracks[int(tid)] = tr
    return OnlineContext(dataset=ctx.dataset, recording_id=ctx.recording_id, fps=ctx.fps,
                         ego_id=ctx.ego_id, frame=ctx.frame,
                         history_frames=ctx.history_frames, tracks=tracks,
                         track_ids=ctx.track_ids, map=ctx.map, occlusion=ctx.occlusion,
                         provenance=dict(ctx.provenance))


def _digest(actions: Sequence[Any]) -> str:
    blob = json.dumps([a.to_dict() for a in actions], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def evaluate_spatial(ctx, predictions: Dict[int, Any], params: Dict[str, Any],
                     half_m: float = 12.0, res_m: float = 6.0, epsilon: float = 0.05,
                     horizon_s: float = 5.0, dt: float = 0.2,
                     samples_per_mode: int = 1, max_cells: int = 64,
                     unknown_policy: str = "upper_bound",
                     unknown_evidence: Optional[Dict[str, Any]] = None,
                     visualization: Optional[Dict[str, Any]] = None,
                     progress_cb=None) -> Dict[str, Any]:
    t0 = time.time()
    ego = int(ctx.ego_id)
    st = (ctx.tracks.get(ego) or {}).get(int(ctx.frame))
    if st is None:
        return {"schema_version": SPATIAL_VERSION, "status": "unavailable",
                "reason": "ego_not_visible", "risk_field": None,
                "avoidability_c": None, "avoidability_e": None, "danger_envelope": None}
    n = int(max(1, round(2 * float(half_m) / float(res_m))))
    while n * n > int(max_cells) and n > 3:
        n -= 1
    res = 2.0 * float(half_m) / float(n)
    x0 = float(st.position[0]) - float(half_m)
    z0 = float(st.position[1]) - float(half_m)
    A_c = np.zeros((n, n), dtype=np.float64)
    A_e = np.zeros((n, n), dtype=np.float64)
    P_e = np.ones((n, n), dtype=np.float64)
    phases: List[List[str]] = []
    flags: List[str] = []
    reasons: List[str] = []
    digest_c = digest_e = None
    cells = 0
    for j in range(n):
        row_phase = []
        for i in range(n):
            x = x0 + (i + 0.5) * res
            z = z0 + (j + 0.5) * res
            c2 = _shift_ctx(ctx, x - float(st.position[0]), z - float(st.position[1]))
            try:
                r = ACS.solve(c2, predictions, params, horizon_s=horizon_s, dt=dt,
                              epsilon=epsilon, samples_per_mode=samples_per_mode,
                              unknown_policy=unknown_policy,
                              unknown_evidence=unknown_evidence, min_samples=1)
            except Exception as exc:  # noqa: BLE001
                A_c[j, i] = math.nan
                A_e[j, i] = math.nan
                P_e[j, i] = math.nan
                row_phase.append("error")
                flags.append("cell_error")
                reasons.append("cell(%d,%d):%r" % (i, j, exc))
                continue
            cells += 1
            A_c[j, i] = r.a_c
            A_e[j, i] = r.a_e
            P_e[j, i] = r.p_hit_min_ue
            row_phase.append(r.phase)
            if r.quality_flags:
                flags.extend(r.quality_flags)
            if digest_c is None and r.best_uc is not None:
                digest_c = _digest([x.action for x in r.action_risks
                                    if x.action.set_name == "uc"])
            if digest_e is None and r.best_ue is not None:
                digest_e = _digest([x.action for x in r.action_risks
                                    if x.action.set_name == "ue"])
        phases.append(row_phase)
        if progress_cb:
            progress_cb(j + 1, n)
    ok = np.isfinite(A_e) & np.isfinite(P_e)
    status = "ok" if ok.all() else ("partial" if ok.any() else "unavailable")
    if cells < n * n:
        flags.append("incomplete_grid")
    # 概率可规避集与危险包络
    omega_e = np.where(ok, (1.0 - A_e) <= epsilon + 1e-12, False)
    omega_c = np.where(ok, (1.0 - A_c) <= epsilon + 1e-12, False)
    danger = np.where(ok, ~omega_e, False)
    # 预测不确定性 → 包络保守重估：按 95% 椭圆（各模态最坏主轴）膨胀危险区。
    # 旧实现是 1.96σ 的各向同性方窗；现在协方差头给出的方向也进入膨胀。
    env = prediction_envelope(predictions)
    sigma_m = float(env.get("major_m") or 0.0) / 1.96 if env.get("major_m") else 0.0
    dil_cells = int(math.ceil(float(env.get("major_m") or 0.0) / max(1e-6, res)))
    if dil_cells > 0 and sigma_m > 0:
        kernel = _ellipse_kernel(float(env["major_m"]) / res,
                                 float(env["minor_m"]) / res,
                                 float(env["angle_rad"]))
        if int(kernel.sum()) > 1:
            danger = _dilate_max(danger.astype(np.uint8), kernel.astype(np.uint8)).astype(bool)
            P_e = _dilate_max(P_e, kernel.astype(np.float64))
            omega_e = ok & ~danger
            # Ω_c 也被危险区覆盖（保守：不确定区域内不算舒适可避）
            omega_c = omega_c & ~danger
            flags.append("uncertainty_dilated")
    contours: List[List[List[float]]] = []
    try:
        import avoidability_field as AVF
        grid = {"x0": x0, "z0": z0, "res": float(res), "nx": n, "nz": n}
        Ae_clean = np.where(ok, A_e, 0.0)
        contours = AVF.contour_segments(Ae_clean, grid, 1.0 - float(epsilon))
    except Exception as exc:  # noqa: BLE001
        flags.append("contour_failed")
        reasons.append("contour:%r" % (exc,))
    # 有效区域：无地图时整格有效，但注明来源
    map_status = getattr(getattr(ctx, "map", None), "status", "unavailable")
    valid = np.ones((n, n), dtype=bool)
    if map_status != "available":
        reasons.append("map_unavailable：未做道路可行性裁剪，整格按有效处理")
    out = {
        "schema_version": SPATIAL_VERSION, "status": status,
        "ego_id": ego, "frame": int(ctx.frame),
        "coordinate_frame": "world_xz",
        "grid": {"x0": x0, "z0": z0, "res": float(res), "nx": n, "nz": n},
        "epsilon": float(epsilon), "horizon_s": float(horizon_s), "dt": float(dt),
        "samples_per_mode": int(samples_per_mode),
        "unknown_policy": unknown_policy,
        "unknown_evidence": unknown_evidence,
        "action_sets": {"uc": {"digest": digest_c, "n": None},
                        "ue": {"digest": digest_e, "n": None},
                        "note": "动作集按每格候选位置重建；digest 取首格"},
        "risk_field": P_e.tolist(),
        "avoidability_c": A_c.tolist(),
        "avoidability_e": A_e.tolist(),
        "omega_c": omega_c.tolist(),
        "omega_e": omega_e.tolist(),
        "danger_envelope": {"mask": danger.tolist(), "contours": contours,
                            "level": 1.0 - float(epsilon),
                            "valid": bool(danger.any()),
                            "reason": (None if danger.any() else "no_cell_below_epsilon")},
        "uncertainty": {"sigma_m": round(float(sigma_m), 4),
                        "radius95_m": round(1.96 * float(sigma_m), 4),
                        "major95_m": round(float(env.get("major_m") or 0.0), 4),
                        "minor95_m": round(float(env.get("minor_m") or 0.0), 4),
                        "angle_rad": round(float(env.get("angle_rad") or 0.0), 6),
                        "dilation_cells": int(dil_cells),
                        "source": str(env.get("source") or "none"),
                        "note": ("95% 椭圆按协方差主轴膨胀（各模态最坏 × 时域最大）"
                                 if sigma_m > 0 else "无预测不确定性，未膨胀")},
        "valid_region": {"mask": valid.tolist(), "source": map_status,
                         "note": "无车道图时不做可行驶性裁剪"},
        "phases": phases,
        "visualization": dict(visualization or {}),
        "quality_flags": sorted(set(flags)),
        "reasons": reasons[:20],
        "cost_ms": round((time.time() - t0) * 1e3, 1),
        "cells": cells,
    }
    if not ok.any():
        out["status"] = "unavailable"
        out["reason"] = "all_cells_failed"
    return out


TEMPORAL_MAX_VERSION = "temporal-max-field/1.0.0"


def _temporal_max_aligned(per_frame: Sequence[Dict[str, Any]], epsilon: float) -> Dict[str, Any]:
    """不同原点的网格按世界坐标对齐后再取 M(x)。"""
    frames = [x for x in per_frame if x and x.get("grid")]
    if not frames:
        return {"schema_version": TEMPORAL_MAX_VERSION, "status": "unavailable",
                "reason": "empty_sequence", "M": None}
    gs = [x["grid"] for x in frames]
    x_min = min(float(g["x0"]) for g in gs)
    z_min = min(float(g["z0"]) for g in gs)
    x_max = max(float(g["x0"]) + int(g["nx"]) * float(g["res"]) for g in gs)
    z_max = max(float(g["z0"]) + int(g["nz"]) * float(g["res"]) for g in gs)
    res = min(float(g["res"]) for g in gs)
    nx = int(math.ceil((x_max - x_min) / res))
    nz = int(math.ceil((z_max - z_min) / res))
    if nx <= 0 or nz <= 0 or nx * nz > 4096:
        return {"schema_version": TEMPORAL_MAX_VERSION, "status": "unavailable",
                "reason": "aligned_grid_too_large:%dx%d" % (nx, nz), "M": None}
    M = np.full((nz, nx), -1, dtype=np.int64)
    for f in sorted(frames, key=lambda x: int(x.get("frame", 0))):
        g = f["grid"]
        om = np.asarray(f.get("omega_e") or [], dtype=bool)
        if om.shape != (int(g["nz"]), int(g["nx"])):
            continue
        for j in range(om.shape[0]):
            for i in range(om.shape[1]):
                if not om[j, i]:
                    continue
                x = float(g["x0"]) + (i + 0.5) * float(g["res"])
                z = float(g["z0"]) + (j + 0.5) * float(g["res"])
                ci = int((x - x_min) / res)
                cj = int((z - z_min) / res)
                if 0 <= ci < nx and 0 <= cj < nz:
                    M[cj, ci] = int(f.get("frame", 0))
    valid = bool((M >= 0).any())
    return {"schema_version": TEMPORAL_MAX_VERSION,
            "status": "ok" if valid else "no_avoidable_cell",
            "grid": {"x0": x_min, "z0": z_min, "res": res, "nx": nx, "nz": nz},
            "coordinate_frame": "world_xz", "epsilon": float(epsilon),
            "M": [[None if int(v) < 0 else int(v) for v in row] for row in M.tolist()],
            "valid": valid,
            "reason": (None if valid else "no_cell_ever_emergency_avoidable"),
            "n_frames": len(frames), "aligned": True}


def temporal_max_grid(per_frame: Sequence[Dict[str, Any]],
                      epsilon: float = 0.05, align: bool = False) -> Dict[str, Any]:
    """M(x) = max{ τ : x ∈ A_e(τ) }（图 04 的"最晚可规避时刻场"）。

    `per_frame` 是同一网格上的多帧空间输出（`evaluate_spatial` 的返回）。逐格取
    "最后一次满足 Ω_e" 的帧号：值越大 = 越晚才失去紧急可避性。
    """
    if align:
        return _temporal_max_aligned(per_frame, epsilon)
    frames = [x for x in per_frame if x and x.get("grid")]
    if not frames:
        return {"schema_version": TEMPORAL_MAX_VERSION, "status": "unavailable",
                "reason": "empty_sequence", "M": None}
    g0 = frames[0]["grid"]
    for f in frames[1:]:
        g = f.get("grid") or {}
        if (abs(float(g.get("x0", 0)) - float(g0["x0"])) > 1e-9
                or abs(float(g.get("z0", 0)) - float(g0["z0"])) > 1e-9
                or int(g.get("nx", -1)) != int(g0["nx"])
                or int(g.get("nz", -1)) != int(g0["nz"])):
            return {"schema_version": TEMPORAL_MAX_VERSION, "status": "unavailable",
                    "reason": "grid_mismatch：多帧空间网格不一致，不能逐格取 max",
                    "M": None}
    nx, nz = int(g0["nx"]), int(g0["nz"])
    M = np.full((nz, nx), -1, dtype=np.int64)
    for f in sorted(frames, key=lambda x: int(x.get("frame", 0))):
        om = np.asarray(f.get("omega_e") or [], dtype=bool)
        if om.shape != (nz, nx):
            continue
        M[om] = int(f.get("frame", 0))
    valid = bool((M >= 0).any())
    return {"schema_version": TEMPORAL_MAX_VERSION, "status": "ok" if valid else "no_avoidable_cell",
            "grid": {k: g0[k] for k in ("x0", "z0", "res", "nx", "nz")},
            "coordinate_frame": "world_xz", "epsilon": float(epsilon),
            "M": [[None if int(v) < 0 else int(v) for v in row] for row in M.tolist()],
            "valid": valid,
            "reason": (None if valid else "no_cell_ever_emergency_avoidable"),
            "n_frames": len(frames)}


def compute_from_window(win, predictions, params, **kwargs) -> Dict[str, Any]:
    """便捷入口：SceneWindow → 空间输出（只用 online_context）。"""
    return evaluate_spatial(win.online_context(), predictions, params, **kwargs)
