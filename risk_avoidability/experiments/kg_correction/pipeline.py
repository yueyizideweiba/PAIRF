# -*- coding: utf-8 -*-
"""KG 校正主流水线（Stage 5）：

    预测 → 已兑现历史误差 / KG 事件 → 校正后验与 ε → **重新求解相态/LRP**

关键约束
--------
* 在线只用 `frame ≤ now`；未来帧不进快照/事件；
* 校正只改后验/不确定性，不改轨迹；
* KG 事件只收紧 ε（`epsilon_after ≤ epsilon_before`）；
* 相态**只**来自求解器返回；事件与校正本身不产生相态；
* 输出带 replay hash，可重放。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import corrector as CORR, epsilon as EPS, events as EV
from .temporal_kg import KG_SCHEMA, build_snapshot

PIPELINE_SCHEMA = "kg-correction-pipeline/1.0.0"


def _hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()[:16]


def _ctx_of(win):
    return win.online_context() if hasattr(win, "online_context") else win


def _rebuild(batch, probs: Sequence[float], p_u: float):
    modes = [dataclasses.replace(m, prob=float(p)) for m, p in zip(batch.modes, probs)]
    nb = dataclasses.replace(batch, modes=modes, p_unknown=float(p_u))
    nb.check()
    return nb


def _mode_last_points(batch) -> List[List[float]]:
    return [list(m.xy[-1]) for m in batch.modes]


def _fde(a, b) -> float:
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def run(windows: Sequence[Any], predictions: Dict[int, Dict[int, Any]],
        solve_fn: Optional[Callable[[Any, Dict[int, Any], float], Any]] = None,
        params: Optional[Dict[str, Any]] = None, base_epsilon: float = 0.05,
        epsilon_policy: Optional[Dict[str, Any]] = None,
        corrector_config: Optional[Dict[str, Any]] = None,
        hit_fde_m: float = 2.0) -> Dict[str, Any]:
    wins = sorted(windows, key=lambda w: int(getattr(w, "frame", 0)))
    if not wins:
        return {"schema_version": PIPELINE_SCHEMA, "status": "unavailable",
                "reason": "empty_windows"}
    eps = float(base_epsilon)
    snapshots: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    # aid -> {target_frame: prediction_info}；同一 agent 每帧都会生成新的
    # 预测，不能让后一帧覆盖前一帧，否则永远等不到已兑现样本。
    pending: Dict[int, Dict[int, Any]] = {}
    stats: Dict[int, Dict[str, Any]] = {}
    err_series: List[Dict[str, Any]] = []
    for win in wins:
        ctx = _ctx_of(win)
        f = int(ctx.frame)
        if hasattr(ctx, "future_ground_truth"):
            raise EV.FutureLeakError("流水线只接受在线上下文")
        preds = dict(predictions.get(f) or {})
        # 已兑现的预测误差（上一批 target 帧结算的 min-FDE）写进节点状态；
        # 第一帧还没有证据就是 None，不编造。
        _pe = {int(aid): float(st["resid"]) for aid, st in stats.items()
               if st.get("resid") is not None}
        snap0 = build_snapshot(win, prediction=preds, pred_error=_pe or None)
        snapshots.append(snap0)
        all_events = EV.derive_events(snapshots, f,
                                      forecasts=(err_series or None))
        new_events = [e for e in all_events if int(e.get("frame", -1)) == f]
        # 传入策略基线与帧间隔：tracking 模式据此让 ε 跟随当前证据强度
        # 上下浮动；不传则退化为只收紧的棘轮。
        _fps = float(getattr(ctx, "fps", 25.0) or 25.0)
        eps_pol = EPS.apply(eps, new_events, epsilon_policy,
                            epsilon_base=float(base_epsilon), dt_s=1.0 / _fps)
        eps = float(eps_pol["epsilon_after"])
        # 已兑现预测误差（只与当前观测比）
        realized = []
        for aid, targets in list(pending.items()):
            info = targets.get(f)
            if info is None:
                continue
            st = (ctx.tracks.get(int(aid)) or {}).get(f)
            if st is not None:
                actual = [float(st.position[0]), float(st.position[1])]
                per_mode = [_fde(p, actual) for p in info["points"]]
                best = min(range(len(per_mode)), key=lambda k: per_mode[k]) if per_mode else None
                realized.append({"agent_id": int(aid), "target_frame": f,
                                 "fde_by_mode": [round(x, 4) for x in per_mode],
                                 "best_mode": best,
                                 "hit": bool(best is not None and per_mode[best] <= hit_fde_m)})
                s = stats.setdefault(int(aid), {"n": 0, "mode_hits": [0] * len(per_mode),
                                                "mode_n": [0] * len(per_mode),
                                                "source": "online_realized"})
                if len(s["mode_hits"]) != len(per_mode):
                    s["mode_hits"] = (s["mode_hits"] + [0] * len(per_mode))[:len(per_mode)]
                    s["mode_n"] = (s["mode_n"] + [0] * len(per_mode))[:len(per_mode)]
                for k, d in enumerate(per_mode):
                    s["mode_n"][k] += 1
                    if d <= hit_fde_m:
                        s["mode_hits"][k] += 1
                s["n"] += 1
                s["resid"] = round(float(min(per_mode)) if per_mode else 0.0, 4)
                s["resid_ref"] = hit_fde_m
            del targets[f]
            if not targets:
                del pending[aid]
        # T4 证据：本帧兑现的 min-FDE（只来自 frame-h 做出的预测，在线安全）
        if realized:
            _best = [min(r["fde_by_mode"]) for r in realized if r.get("fde_by_mode")]
            if _best:
                err_series.append({"frame": int(f), "resid": round(float(min(_best)), 4)})
        # 校正后验（不改轨迹）
        corrected: Dict[int, Any] = {}
        corr_log = {}
        for aid, batch in preds.items():
            probs = [float(m.prob) for m in batch.modes]
            corr = CORR.correct_probs(probs, float(batch.p_unknown),
                                      stats.get(int(aid)), corrector_config)
            corrected[int(aid)] = _rebuild(batch, corr["p_after"], corr["p_u_after"])
            corr_log[int(aid)] = corr
        # 重新求解相态（唯一相态来源）
        if solve_fn is not None:
            res = solve_fn(ctx, corrected, eps)
        else:
            from ..solver import action_conditioned_solver as ACS
            res = ACS.solve(ctx, corrected, dict(params or {}), epsilon=eps,
                            samples_per_mode=1, min_samples=1)
        # 记录：下一帧对已预测轨迹求误差
        horizon_steps = None
        for aid, batch in corrected.items():
            n_steps = len(batch.modes[0].xy) if batch.modes else 0
            horizon_steps = n_steps
            target = f + max(1, n_steps)
            pending.setdefault(int(aid), {})[target] = {
                "target": target, "points": _mode_last_points(batch)}
        snapshots[-1] = build_snapshot(win, prediction=corrected, solver_result=res,
                                       pred_error=_pe or None)
        records.append({"frame": f, "n_events": len(new_events),
                        "events": new_events,
                        "epsilon": eps_pol, "corrections": corr_log,
                        "realized": realized,
                        "phase": getattr(res, "phase", None),
                        "a_c": getattr(res, "a_c", None),
                        "a_e": getattr(res, "a_e", None),
                        "p_hit0": getattr(res, "p_hit0", None),
                        # 建议动作必须和 phase 出自**同一次**求解：序列路径会用
                        # 收紧后的 ε 重解并覆盖 phase，若 action 还留着单窗口那次
                        # 的结果，就会出现 phase=safe 而 action=best_ue 的矛盾。
                        "action": (res.to_dict().get("action")
                                   if hasattr(res, "to_dict") else None),
                        "source": "solver_after_correction"})
    all_events = EV.derive_events(snapshots, int(_ctx_of(wins[-1]).frame),
                                  forecasts=(err_series or None))
    record_core = [{k: v for k, v in r.items() if k not in ("events",)}
                   for r in records]
    replay = _hash({"frames": [r["frame"] for r in records],
                    "records": record_core, "events": all_events,
                    "base_epsilon": base_epsilon})
    return {"schema_version": PIPELINE_SCHEMA, "status": "ok",
            "n_frames": len(records), "records": records,
            "events": all_events, "event_summary": EV.summarize(all_events),
            "epsilon_final": eps, "replay_hash": replay,
            "evidence_stats": {str(k): v for k, v in stats.items()},
            "corrector": {"schema_version": CORR.CORRECTOR_VERSION,
                          "config": dict(CORR.DEFAULT_CONFIG, **(corrector_config or {}))},
            "guards": {"only_tighten": all((r["epsilon"]["epsilon_after"]
                                            <= r["epsilon"]["epsilon_before"] + 1e-12)
                                           for r in records),
                       # tracking 模式允许 ε 在证据消退后回弹，只保证不越过
                       # [floor, base] 区间；additive 模式才要求 only_tighten。
                       "within_bounds": all(
                           (float(r["epsilon"]["epsilon_after"])
                            >= float(r["epsilon"].get("floor", 0.0)) - 1e-12
                            and float(r["epsilon"]["epsilon_after"])
                            <= float(base_epsilon) + 1e-12) for r in records),
                       "epsilon_mode": (records[0]["epsilon"].get("mode")
                                        if records else None),
                       "phase_source": "solver_only",
                       "future_leak": False}}


def save_artifacts(result: Dict[str, Any], out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name, obj in (("calibrator.json", result.get("corrector") or {}),
                      ("evidence.json", {"stats": result.get("evidence_stats"),
                                         "event_summary": result.get("event_summary")}),
                      ("record.json", {k: v for k, v in result.items() if k != "events"})):
        p = os.path.join(out_dir, name)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=2, allow_nan=False)
        paths[name] = p
    ep = os.path.join(out_dir, "events.jsonl")
    with open(ep, "w", encoding="utf-8") as fh:
        for e in result.get("events") or []:
            fh.write(json.dumps(e, ensure_ascii=False, allow_nan=False) + "\n")
    paths["events.jsonl"] = ep
    rp = os.path.join(out_dir, "replay.sha256")
    with open(rp, "w", encoding="utf-8") as fh:
        fh.write(str(result.get("replay_hash")) + "\n")
    paths["replay.sha256"] = rp
    return paths
