# -*- coding: utf-8 -*-
"""KG 事件（Stage 5）：复用 `kg_mutation` 的快照差分，输出精简 T1–T4 事件。

在线约束：只接受 `frame ≤ now` 的快照；事件只描述"已发生的变化"，不携带相态标签。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence

from .temporal_kg import assert_online

EVENT_SCHEMA = "kg-events/1.0.0"
FAMILIES = ("T1", "T2", "T3", "T4")
TIGHTEN_TYPES = {"edge_birth", "escalation", "type_flip", "dom_switch",
                 "chain_emerges", "component_merge", "component_split", "occlude",
                 "rule_violation", "phi_jump", "resid_jump"}
NO_LOOSEN_TYPES = {"reveal", "deescalation", "rule_restore", "edge_death"}


def _to_mutation_format(snap: Dict[str, Any]) -> Dict[str, Any]:
    """把新 KG 快照转成 `kg_mutation.mutation_series` 需要的结构（诊断口径）。"""
    raw_nodes = snap.get("nodes") or {}
    nodes_map = raw_nodes if isinstance(raw_nodes, dict) else {}
    edges = {}
    for k, e in (snap.get("edges") or {}).items():
        # 只把冲突边喂给差分算子：in_lane/occludes 是结构关系，不是风险变化，
        # 否则 T1 会把"进了另一条车道"误判成冲突出生。
        if e.get("kind", "conflict") != "conflict":
            continue
        # 预测空间里不可达的配对（邻道平行、远处同向车）不算冲突边。没有预测
        # 时 `reachable` 缺省为 True，保持旧口径。
        if e.get("reachable") is False:
            continue
        a, b = e["a"], e["b"]
        na, nb = nodes_map.get(a, {}), nodes_map.get(b, {})
        # 运动学诊断：闭合速度²/(2·距离) → 所需减速度；无法算时给 inf
        va = na.get("vel") or [0.0, 0.0]
        vb = nb.get("vel") or [0.0, 0.0]
        dx = (nb.get("pos") or [0, 0])[0] - (na.get("pos") or [0, 0])[0]
        dz = (nb.get("pos") or [0, 0])[1] - (na.get("pos") or [0, 0])[1]
        dist = max(1e-6, (dx * dx + dz * dz) ** 0.5)
        rvx, rvz = va[0] - vb[0], va[1] - vb[1]
        closing = max(0.0, (rvx * dx + rvz * dz) / dist)
        a_req = float("inf") if closing <= 1e-6 else closing * closing / (2.0 * dist)
        level = e.get("level")
        if level not in ("safe", "warn", "danger", "occurrence"):
            level = "safe"
            ego = snap.get("ego_id")
            node = nodes_map.get(str(int(ego)), {}) if ego is not None else {}
            ph = node.get("phase")
            if ph in ("warning", "warn"):
                level = "warn"
            elif ph in ("danger", "occurrence"):
                level = ph
        tup = (a, b) if a <= b else (b, a)
        edges[tup] = {"a": a, "b": b, "type": e.get("relation", "conflict"),
                      "relation": e.get("relation"), "level": level,
                      "interaction": e.get("relation"),
                      "lane_band": e.get("lane_band"),
                      "reachable": e.get("reachable"),
                      "pred_min_gap_m": e.get("pred_min_gap_m"),
                      "a_req": a_req, "source_frame": snap["frame"],
                      "provenance": e.get("provenance")}
    snap2 = dict(snap)
    snap2["edges"] = edges
    snap2["nodes"] = list(nodes_map.keys()) if nodes_map else list(raw_nodes)
    snap2["occlusions"] = list(snap.get("occlusions") or [])
    snap2["rules"] = list(snap.get("rules") or [])
    return snap2


def derive_events(snaps: Sequence[Dict[str, Any]], now_frame: int,
                  forecasts: Optional[Sequence[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """只根据 `frame ≤ now` 的快照差分生成事件。"""
    assert_online(snaps, now_frame)
    use = [s for s in snaps if int(s.get("frame", -1)) <= int(now_frame)]
    if len(use) < 2:
        return []
    import kg_mutation as KM
    raw = KM.mutation_series([_to_mutation_format(s) for s in use], forecasts=forecasts)
    out: List[Dict[str, Any]] = []
    for e in raw:
        if int(e.get("frame", -1)) > int(now_frame):
            continue
        e2 = dict(e)
        e2["schema_version"] = EVENT_SCHEMA
        e2["observed_at"] = int(e2.get("frame", -1))
        e2["independent"] = bool(KM.INDEPENDENT.get(e2.get("type"), False))
        e2["tightens_epsilon"] = bool(e2.get("type") in TIGHTEN_TYPES)
        e2["no_loosen"] = bool(e2.get("type") in NO_LOOSEN_TYPES)
        e2["event_id"] = hashlib.sha256(
            json.dumps([e2.get("frame"), e2.get("type"), e2.get("family"),
                        e2.get("edge")], sort_keys=True).encode("utf-8")).hexdigest()[:12]
        e2["provenance"] = {"source": "snapshot_diff", "schema": EVENT_SCHEMA}
        if "phase" in e2:                      # 防御：事件不得携带相态
            e2.pop("phase", None)
        out.append(e2)
    return out


def summarize(events: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_family = {f: 0 for f in FAMILIES}
    by_type: Dict[str, int] = {}
    for e in events:
        by_family[str(e.get("family"))] = by_family.get(str(e.get("family")), 0) + 1
        by_type[str(e.get("type"))] = by_type.get(str(e.get("type")), 0) + 1
    return {"schema_version": "kg-event-summary/1.0.0", "n": len(events),
            "by_family": by_family, "by_type": by_type,
            "first_frame": min([e["frame"] for e in events], default=None),
            "last_frame": max([e["frame"] for e in events], default=None),
            "tighten_events": sum(1 for e in events if e.get("tightens_epsilon")),
            "no_loosen_events": sum(1 for e in events if e.get("no_loosen"))}
