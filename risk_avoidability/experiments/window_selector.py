# -*- coding: utf-8 -*-
"""候选窗口选择（Stage 1）：显式指定 或 可解释的自动选窗。

**信息边界**
------------
自动选窗只允许用 **当前帧及以前** 的信息给候选打分（ego 是否可见、附近有几个人、
最近距离多少）。未来帧只用于两件事：
  1. 判断"这个窗口有没有足够未来帧"（离线样本可用性）；
  2. 离线评测时算标签 —— 不参与在线输入。
返回的 `uses_future_for` 字段明确列出未来被用在了哪里，避免"偷偷拿未来调窗口"。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .scene_contract import SceneWindowError

SCORER_VERSION = "window-selector/1.0.0"


def _present_at(tr: Dict[int, Dict[str, Any]], f: int) -> bool:
    return int(f) in tr


def _neighbors(rec: Dict[str, Any], ego: int, frame: int, radius_m: float) -> List[Tuple[int, float]]:
    tracks = rec["tracks"]
    ego_raw = (tracks.get(int(ego)) or {}).get(int(frame))
    if ego_raw is None:
        return []
    out = []
    for tid, tr in tracks.items():
        if int(tid) == int(ego):
            continue
        raw = tr.get(int(frame))
        if raw is None:
            continue
        d = math.hypot(float(raw["x"]) - float(ego_raw["x"]),
                       float(raw["z"]) - float(ego_raw["z"]))
        if d <= float(radius_m):
            out.append((int(tid), d))
    out.sort(key=lambda x: x[1])
    return out


def select_explicit(rec: Dict[str, Any], ego_id: int, current_frame: int,
                    radius_m: float = 80.0) -> Dict[str, Any]:
    """用户显式指定 ego 与当前帧：只做合法性检查，不打分。"""
    tracks = rec["tracks"]
    if int(ego_id) not in tracks:
        raise SceneWindowError("ego_missing", "ego %d 不在 recording 里" % int(ego_id))
    if not _present_at(tracks[int(ego_id)], int(current_frame)):
        raise SceneWindowError("ego_not_visible",
                               "ego %d 在帧 %d 不可见" % (int(ego_id), int(current_frame)))
    near = _neighbors(rec, int(ego_id), int(current_frame), radius_m)
    return {"current_frame": int(current_frame), "ego_id": int(ego_id),
            "others": [t for t, _ in near], "n_others": len(near),
            "score": None, "reason": "用户显式指定", "uses_future_for": [],
            "scorer": SCORER_VERSION}


def auto_select(rec: Dict[str, Any], n_windows: int = 3, win_len: int = 40,
                radius_m: float = 80.0, min_others: int = 2,
                history_frames: int = 50, future_frames: int = 30,
                require_future: bool = True, min_ego_frames: int = 10,
                min_ego_future: int = 5) -> List[Dict[str, Any]]:
    """可解释的自动选窗：按"当前帧附近的交互强度"排序，未来只用于可用性检查。"""
    tracks = rec["tracks"]
    nf = int(rec["num_frames"])
    if nf <= 0:
        return []
    # 候选：在 recording 里出现足够久的轨迹才配当 ego（避免碎片）
    ego_cands = []
    for tid, tr in tracks.items():
        if len(tr) < int(min_ego_frames):
            continue
        ego_cands.append((len(tr), int(tid)))
    ego_cands.sort(reverse=True)
    out: List[Dict[str, Any]] = []
    seen = set()
    for _, ego in ego_cands:
        tr = tracks[ego]
        frames = sorted(tr)
        # 候选当前帧：ego 出现过的帧，按交互强度打分（只用 ≤ current 的信息）
        scored = []
        for f in frames:
            near = _neighbors(rec, ego, f, radius_m)
            if len(near) < int(min_others):
                continue
            min_d = near[0][1] if near else float("inf")
            score = len(near) * 1.0 + max(0.0, 1.0 - min_d / max(1.0, float(radius_m)))
            scored.append((score, int(f), [t for t, _ in near], float(min_d)))
        if not scored:
            continue
        scored.sort(key=lambda x: (-x[0], x[1]))
        for score, f, others, min_d in scored:
            if len(out) >= int(n_windows):
                break
            key = f
            if key in seen:
                continue
            # 未来可用性：只影响"能否做离线样本"，不改变输入
            fut = list(range(f + 1, f + 1 + int(future_frames)))
            fut_avail = [x for x in fut if x < nf]
            if require_future and len(fut_avail) < max(1, int(0.5 * future_frames)):
                continue
            # ego 自己也得真有未来帧（否则离线样本无标签；只用于可用性，不进在线输入）
            ego_fut = [x for x in fut if x in tr]
            need_fut = max(1, min(int(min_ego_future), int(future_frames)))
            if require_future and len(ego_fut) < need_fut:
                continue
            hist = [x for x in range(max(0, f - int(history_frames) + 1), f + 1) if x in tr]
            if len(hist) < min(5, int(history_frames)):
                continue
            seen.add(key)
            out.append({"current_frame": int(f), "ego_id": int(ego),
                        "others": others, "n_others": len(others),
                        "min_neighbor_m": round(min_d, 3), "score": round(score, 4),
                        "n_history_frames": len(hist),
                        "reason": ("ego 可见，半径 %.0f m 内有 %d 个参与者，最近 %.1f m"
                                   % (radius_m, len(others), min_d)),
                        "uses_future_for": (["availability"] if require_future else []),
                        "scorer": SCORER_VERSION})
        if len(out) >= int(n_windows):
            break
    return out


def explain(selection: Dict[str, Any]) -> str:
    """把一条选窗结果转成一行中文说明（给日志/前端用）。"""
    return ("f=%s ego=%s others=%s（%s）score=%s"
            % (selection.get("current_frame"), selection.get("ego_id"),
               selection.get("others"), selection.get("reason"),
               selection.get("score")))
