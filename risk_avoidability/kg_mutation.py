"""图突变算子：把「知识图谱的剧变」写成可计算、可归因的事件流。

输入是 `scene_kg.SceneKG.snapshots()` 的逐帧快照（节点/边/关系/遮挡/规则），
输出统一事件：

    {frame, type, family, edge, from, to, magnitude, evidence}

家族（与 docs/kg_lrp_hq_report.md §3.3 对齐）：
  T1 拓扑：冲突边生灭、升级/降级、分量合并/分裂、链式出现
  T2 关系：关系标签翻转、支配伙伴切换
  T3 感知/规则：遮挡出现/解除（reveal）、让行规则违反
  T4 度量：临界度 Φ 跳变、极点拟合残差跳变（模型断点）

关键设计（来自 hq 数据集的教训）：
  `edge_birth` 只是 `a_req` 越过 0，`escalation` 只是越过 comfort 阈值——
  它们**不是独立观测**。真正独立的是 T2/T3 和 T4 的模型残差。本模块把两者
  都保留，但在事件里显式标注 `independent` 字段，融合时只给独立事件高权重。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

LEVEL_ORDER = {"safe": 0, "warn": 1, "danger": 2, "occurrence": 3}
INDEPENDENT = {
    "type_flip": True, "dom_switch": True, "component_merge": True,
    "component_split": True, "reveal": True, "occlude": True,
    "rule_violation": True, "rule_restore": True, "chain_emerges": True,
    "resid_jump": True, "phi_jump": False,
    "edge_birth": False, "edge_death": False, "escalation": False,
    "deescalation": False, "zone_cross": False,
}


def _key(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _components(edges: Iterable[Tuple[str, str]], nodes: Sequence[str]) -> Dict[str, int]:
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b in edges:
        union(a, b)
    return {n: find(n) for n in nodes}


def _phi(snap: Dict[str, Any]) -> float:
    vals = [e["a_req"] for e in snap["edges"].values()]
    if not vals:
        return 1.0
    if any(not math.isfinite(v) for v in vals):
        return -0.5
    return 1.0 - min(1.5, min(vals) / 8.0)


def mutation_series(snaps: Sequence[Dict[str, Any]],
                    forecasts: Optional[Sequence[Dict[str, Any]]] = None,
                    phi_jump: float = 0.15, resid_jump: float = 0.10) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    prev: Optional[Dict[str, Any]] = None
    prev_phi: Optional[float] = None
    prev_rules: Dict[str, bool] = {}
    prev_occl: set = set()
    for snap in snaps:
        f = int(snap["frame"])
        cur_edges = snap["edges"]
        cur_nodes = list(snap["nodes"])
        cur_conf = [k for k, e in cur_edges.items() if e["level"] != "safe"]
        cur_occl = set(snap.get("occlusions") or [])
        cur_rules = {str(r.get("s")) + "|" + str(r.get("r")) + "|" + str(r.get("o")): bool(r.get("violated"))
                     for r in (snap.get("rules") or [])}
        if prev is not None:
            for k, e in cur_edges.items():
                old = prev["edges"].get(k)
                if old is None:
                    if e["level"] != "safe":
                        events.append({"frame": f, "type": "edge_birth", "family": "T1",
                                       "edge": list(k), "to": e["level"], "magnitude": 1.0,
                                       "evidence": {"a_req": e["a_req"]}})
                    continue
                if LEVEL_ORDER.get(old["level"], 0) != LEVEL_ORDER.get(e["level"], 0):
                    ol, nl = old["level"], e["level"]
                    if nl == "safe":
                        typ = "edge_death"
                    elif ol == "safe":
                        typ = "edge_birth"
                    elif nl == "occurrence":
                        typ = "zone_cross"
                    elif LEVEL_ORDER[nl] > LEVEL_ORDER[ol]:
                        typ = "escalation"
                    else:
                        typ = "deescalation"
                    events.append({"frame": f, "type": typ, "family": "T1", "edge": list(k),
                                   "from": ol, "to": nl, "magnitude": 1.0,
                                   "evidence": {"a_req": e["a_req"]}})
                if old.get("relation") and e.get("relation") and old["relation"] != e["relation"]:
                    # 语义化之后的关系标签：following/leading（同车道前车）、adjacent
                    # （邻道）、crossing/oncoming（交叉/对向）、separated。跨"同车道 ↔
                    # 交叉/对向"的翻转意味着一条真正的冲突通道打开或关闭，记满幅；
                    # 邻道与同车道之间的翻转（变道）也记满幅；其余记半幅。
                    _same = {"following", "leading", "adjacent"}
                    _cross = {"crossing", "oncoming"}
                    if ({old["relation"], e["relation"]} & _same
                            and {old["relation"], e["relation"]} & _cross):
                        mag = 1.0
                    elif {old["relation"], e["relation"]} == {"following", "leading"}:
                        mag = 0.5
                    elif ({old["relation"], e["relation"]} & {"adjacent"}
                          and {old["relation"], e["relation"]} & {"following", "leading"}):
                        mag = 1.0
                    else:
                        mag = 0.5
                    events.append({"frame": f, "type": "type_flip", "family": "T2", "edge": list(k),
                                   "from": old["relation"], "to": e["relation"], "magnitude": mag,
                                   "evidence": {}})
            # 支配伙伴切换
            pd, cd = prev.get("dom"), snap.get("dom")
            if pd and cd:
                pk = _key(pd["a"], pd["b"])
                ck = _key(cd["a"], cd["b"])
                if pk != ck:
                    events.append({"frame": f, "type": "dom_switch", "family": "T2",
                                   "edge": list(ck), "from": list(pk), "to": list(ck),
                                   "magnitude": 1.0, "evidence": {}})
            # 分量合并 / 分裂：只有"两个已有的冲突簇合并"才算拓扑事件。
            # 2 主体场景里"新边出现 → 分量 2→1"只是 edge_birth 的另一种写法，
            # 不能标成独立拓扑前兆（hq 的教训）。
            cc_prev = _components(prev.get("_conf", []), prev["nodes"])
            cc_cur = _components(cur_conf, cur_nodes)
            prev_groups: Dict[int, set] = {}
            for n, c in cc_prev.items():
                prev_groups.setdefault(c, set()).add(n)
            cur_groups: Dict[int, set] = {}
            for n, c in cc_cur.items():
                cur_groups.setdefault(c, set()).add(n)
            merged = []
            for _c, members in cur_groups.items():
                roots = {cc_prev[n] for n in members if n in cc_prev}
                sizes = [len(prev_groups[r]) for r in roots if r in prev_groups]
                if len([x for x in sizes if x >= 2]) >= 2:
                    merged.append(sorted(members))
            for members in merged:
                events.append({"frame": f, "type": "component_merge", "family": "T1",
                               "edge": [], "magnitude": float(len(members)),
                               "evidence": {"members": members}})
            # 分裂：一个 >=4 的冲突簇拆成两个 >=2 的簇
            for _c, members in prev_groups.items():
                subs = {cc_cur[n] for n in members if n in cc_cur}
                sizes = [len([x for x in members if cc_cur.get(x) == s]) for s in subs]
                if len([x for x in sizes if x >= 2]) >= 2:
                    events.append({"frame": f, "type": "component_split", "family": "T1",
                                   "edge": [], "magnitude": float(len(members)),
                                   "evidence": {"members": sorted(members)}})
            # 链式：同一冲突分量里出现 >=3 个主体（A→B→C）
            comps: Dict[int, set] = {}
            for n, c in cc_cur.items():
                comps.setdefault(c, set()).add(n)
            chain_sets = {tuple(sorted(m)) for m in comps.values() if len(m) >= 3}
            for members in sorted(chain_sets - set(prev.get("_chain_sets") or set())):
                events.append({"frame": f, "type": "chain_emerges", "family": "T1",
                               "edge": [], "magnitude": float(len(members)),
                               "evidence": {"members": list(members)}})
            # 遮挡出现/解除
            for e in sorted(cur_occl - prev_occl):
                events.append({"frame": f, "type": "occlude", "family": "T3",
                               "edge": list(e) if isinstance(e, (list, tuple)) else [e],
                               "magnitude": 1.0, "evidence": {}})
            for e in sorted(prev_occl - cur_occl):
                events.append({"frame": f, "type": "reveal", "family": "T3",
                               "edge": list(e) if isinstance(e, (list, tuple)) else [e],
                               "magnitude": 1.0, "evidence": {}})
            # 规则违反 / 恢复
            for k, v in cur_rules.items():
                if v and not prev_rules.get(k):
                    events.append({"frame": f, "type": "rule_violation", "family": "T3",
                                   "edge": k.split("|"), "magnitude": 1.0, "evidence": {}})
                elif not v and prev_rules.get(k):
                    events.append({"frame": f, "type": "rule_restore", "family": "T3",
                                   "edge": k.split("|"), "magnitude": 1.0, "evidence": {}})
            # T4 水平跳变（不独立）
            phi = _phi(snap)
            if prev_phi is not None and abs(phi - prev_phi) > phi_jump:
                events.append({"frame": f, "type": "phi_jump", "family": "T4", "edge": [],
                               "magnitude": abs(phi - prev_phi), "evidence": {"phi": phi}})
        prev_phi = _phi(snap)
        prev_rules = cur_rules
        prev_occl = cur_occl
        snap = dict(snap)
        snap["_conf"] = cur_conf
        _cc = _components(cur_conf, cur_nodes)
        _comps: Dict[int, set] = {}
        for n, c in _cc.items():
            _comps.setdefault(c, set()).add(n)
        snap["_chain_sets"] = {tuple(sorted(m)) for m in _comps.values() if len(m) >= 3}
        prev = snap
    # T4 残差跳变（需要 lrp_forecast 的逐帧 resid）
    if forecasts:
        prev_r = None
        for row in forecasts:
            r = row.get("resid")
            if r is not None and prev_r is not None and r > resid_jump and r > 1.5 * max(prev_r, 1e-3):
                events.append({"frame": int(row["frame"]), "type": "resid_jump", "family": "T4",
                               "edge": [], "magnitude": float(r - prev_r),
                               "evidence": {"resid": float(r)}})
            if r is not None:
                prev_r = r
    for e in events:
        e["independent"] = bool(INDEPENDENT.get(e["type"], True))
    events.sort(key=lambda x: (x["frame"], x["type"]))
    return events


def annotate_leads(events: Sequence[Dict[str, Any]], lrp: Optional[int]) -> List[Dict[str, Any]]:
    out = []
    for e in events:
        e = dict(e)
        e["lead"] = None if lrp is None else int(lrp) - int(e["frame"])
        out.append(e)
    return out


def event_summary(events: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by: Dict[str, List[int]] = {}
    for e in events:
        if e.get("lead") is not None and e["lead"] > 0:
            by.setdefault(e["type"], []).append(int(e["lead"]))
    return {k: {"n": len(v), "median_lead": float(np.median(v)),
                "max_lead": int(max(v))} for k, v in by.items()}
