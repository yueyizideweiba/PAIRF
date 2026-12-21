# -*- coding: utf-8 -*-
"""Executable-LRP（Stage 6）：在隔离副本里逐帧闭环 probe，验证"真正能执行"的最后帧。

规则
----
* 从判据 LRP 向前（更早）逐帧 probe，取**最后真实成功**的帧；
* probe 只在场景副本上做：`hash_fn` 校验原场景未被改动；失败恢复并回滚 AEB；
* 数据集回放用环境真值推进时，必须标 `offline_ground_truth`，只算离线可执行性验证；
* probe 不写正式 KG / 历史 / 场景。
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional, Sequence

EXEC_LRP_VERSION = "executable-lrp/1.0.0"


def probe(criterion_lrp: Optional[int], candidate_frames: Sequence[int],
          probe_fn: Callable[[int], Dict[str, Any]],
          hash_fn: Optional[Callable[[], str]] = None,
          offline_ground_truth: bool = False,
          min_gap_m: float = 0.3) -> Dict[str, Any]:
    """`probe_fn(f)` 必须在副本/无副作用上下文里跑，返回 {success, reason, min_gap_m, ...}。"""
    out = {"schema_version": EXEC_LRP_VERSION, "status": "unavailable",
           "executable_lrp": None, "criterion_lrp": criterion_lrp,
           "mode": "offline_ground_truth" if offline_ground_truth else "online_closed_loop",
           "offline_note": ("使用环境真值推进：只作离线可执行性验证，不代表部署时可得未来知识"
                            if offline_ground_truth else None),
           "attempts": [], "scene_restored": True, "aeb_rollback": False,
           "probe_writes": []}
    if criterion_lrp is None:
        out["reason"] = "no_criterion_lrp"
        return out
    h0 = hash_fn() if hash_fn else None
    frames = sorted([int(f) for f in candidate_frames if int(f) <= int(criterion_lrp)],
                    reverse=True)
    if not frames:
        out["reason"] = "no_frame_at_or_before_criterion_lrp"
        return out
    last_ok = None
    for f in frames:
        try:
            r = probe_fn(int(f)) or {}
        except Exception as exc:  # noqa: BLE001
            r = {"success": False, "reason": "probe_error:%r" % (exc,)}
        gap = r.get("min_gap_m")
        success = bool(r.get("success")) and (gap is None or float(gap) >= float(min_gap_m))
        out["attempts"].append({"frame": int(f), "success": bool(success),
                                "reason": r.get("reason"),
                                "min_gap_m": gap,
                                "friction": r.get("max_friction_utilization")})
        if success:
            last_ok = int(f)
            break
    if hash_fn is not None:
        out["scene_restored"] = (hash_fn() == h0)
    out["executable_lrp"] = last_ok
    if last_ok is not None:
        out["status"] = "ok"
    else:
        out["status"] = "failed"
        out["aeb_rollback"] = True
        out["reason"] = "no_frame_passed_probe：恢复场景并回滚 AEB"
    out["n_attempts"] = len(out["attempts"])
    out["note"] = ("probe 只在副本上跑；不写正式场景/KG/历史"
                   if out["scene_restored"] else "警告：场景哈希变化，probe 未被隔离")
    return out


def deep_copy_scene(scene: Any) -> Any:
    return copy.deepcopy(scene)


def scene_hash(scene: Any) -> str:
    import hashlib
    import json
    return hashlib.sha256(json.dumps(scene, sort_keys=True, default=str).encode()).hexdigest()[:16]
