#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""runs/kg_v3 三臂配对分析（车道感知标签 + 存在性边界）。

与旧 `analyze_lrp_gate.py` 的区别只在**口径**，不在脚本结构：

* 标签：旧版用"未来 3 s 中心距 <6 m"，会把邻道并排行驶算成危险；
  这里读 `runs/kg_cases/labels_lane.json`（横向包围盒重叠时的面间距 <1 m）。
  两者都输出，便于在报告里量化"换标签后旧结论塌了多少"。
* 门控：旧版用 `lrp_probability`（模态质量加权），会随预测器把质量放在
  对向/邻道模态而漂移；新版用 `lrp_any`（存在性），与 runner 的
  `_lrp_gate` 一致。
* 三臂：off / kg_sem（只有事件族与预算）/ kg_lrp（完整）。

产物：runs/kg_v3/kg_v3_stats.json, runs/kg_v3/kg_v3_table.md
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = (("off", "移除知识图谱"), ("kg_sem", "仅事件族与预算"), ("kg_lrp2", "完整框架"))
# 四臂口径（论文 4.9 节）：在上面三臂之外单列"仅边界通道"。它不是一次独立的
# 判据运行，而是边界门控信号本身（与预算通道是否开启无关）单独作判据时的表现，
# 对应下面的 gate_only 混淆矩阵；这一臂没有 phase 安全/预警/危险/发生 的四级分布，
# 因为它只输出"越界/不越界"二值，不经过第四阶段求解器重新赋相态。
BOUNDARY_ONLY_KEY = "gate_only"
BOUNDARY_ONLY_LABEL = "仅边界通道"
DS = ("highD", "exiD", "inD", "rounD")


def entropy(counts):
    n = sum(counts.values())
    if n <= 0:
        return 0.0
    ps = [v / n for v in counts.values() if v > 0]
    if len(ps) <= 1:
        return 0.0
    return float(-sum(p * math.log(p) for p in ps) / math.log(5))


def load_arm(arm):
    out = {}
    for p in glob.glob(os.path.join(ROOT, "runs", "kg_v3", arm, "*", "*", "*",
                                    "windows", "*.json")):
        d = json.load(open(p, encoding="utf-8"))
        case = p.replace("\\", "/").split("/")[-4]          # r6_e908
        rec, ego = case.split("_")
        key = (d["dataset"], "%s_%s" % (rec, ego.lstrip("e")), int(d["frame"]))
        out[key] = d
    return out


def compound_labels():
    """复合冲突标签：面间距 <1 m 或所需减速度 DRAC>3 m/s^2，均由真值轨迹算。

    只有"差点撞上"一种形态时，高速跟驰中必须急刹的帧全被记成安全，任何
    提出预警的方法都会被记成误报；复合标签把"动力学上必须急刹"也算冲突。
    """
    path = os.path.join(ROOT, "runs", "kg_cases", "labels_compound.json")
    d = json.load(open(path, encoding="utf-8"))
    lab = {}
    for ds, cases in d.items():
        for k, frames in cases.items():
            for f, v in frames.items():
                lab[(ds, k, int(f))] = int(v.get("haz", 0)) if isinstance(v, dict) else 0
    return lab


def center_labels():
    """旧口径（中心距 <6 m），只用于量化"换标签"的影响。"""
    lab = {}
    for ds in DS:
        d = json.load(open(os.path.join(ROOT, "runs", "paper", "%s.json" % ds),
                           encoding="utf-8"))
        for c in d["cases"]:
            ego = str(c["ego"])
            tr = {str(k): {int(x[0]): (x[1], x[2]) for x in v}
                  for k, v in c["tracks"].items()}
            kd = "r%d_%s" % (c["recording"], ego)
            for f in sorted(tr.get(ego, {})):
                best = 1e9
                for pid, t in tr.items():
                    if pid == ego:
                        continue
                    for k in range(0, 76, 2):
                        a, e = t.get(f + k), tr[ego].get(f + k)
                        if a is None or e is None:
                            continue
                        best = min(best, math.hypot(a[0] - e[0], a[1] - e[1]))
                lab[(ds, kd, f)] = best
    return lab


def confusion(keys, y, decide):
    tp = fp = fn = tn = 0
    for k in keys:
        a = decide(k)
        h = y[k]
        if a and h:
            tp += 1
        elif a:
            fp += 1
        elif h:
            fn += 1
        else:
            tn += 1
    pos, neg = tp + fn, fp + tn
    prec = 100.0 * tp / max(1, tp + fp)
    rec = 100.0 * tp / max(1, pos)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"n": len(keys), "positives": pos, "negatives": neg,
            "miss": (round(100.0 - rec, 2) if pos else None),
            "fa": (round(100.0 * fp / max(1, neg), 2) if neg else None),
            "recall": round(rec, 2), "precision": round(prec, 2), "f1": round(f1, 2),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "runs", "kg_v3"))
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--lrp-source", choices=("prob", "any"), default="prob")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--hazard-m", type=float, default=1.0)
    a = ap.parse_args()

    data = {name: load_arm(name) for name, _ in ARMS}
    keys = sorted(set.intersection(*[set(v) for v in data.values()]))
    lab_lane = compound_labels()
    lab_ctr = center_labels()
    keys = [k for k in keys if k in lab_lane]
    y = {k: bool(lab_lane[k]) for k in keys}
    y_ctr = {k: (lab_ctr.get(k, 1e9) < 6.0) for k in keys}
    print("配对帧 %d｜车道感知危险 %d｜中心距<6m 危险 %d"
          % (len(keys), sum(y.values()), sum(y_ctr.values())))

    by_case = collections.defaultdict(list)
    for k in keys:
        by_case[k[:2]].append(k)
    for v in by_case.values():
        v.sort(key=lambda x: x[2])

    def lrp_any(arm, k):
        d = data[arm][k]
        lr = ((d.get("lrp") or {}).get("physical")
              or (d.get("risk") or {}).get("physical_lrp") or {})
        v = lr.get("lrp_probability") if a.lrp_source == "prob" else lr.get("lrp_any")
        if v is None:
            v = 1.0 if lr.get("status") == "ok" and lr.get("lrp_probability") else 0.0
        return float(v or 0.0)

    def gate(k):
        v = by_case[k[:2]]
        i = v.index(k)
        seq = [lrp_any("kg_lrp2", x) for x in v[max(0, i - a.window + 1):i + 1]]
        return sum(1 for x in seq if x > a.tau) >= a.k

    # ---------------- 三臂判决（phase != safe）
    def decide(arm):
        return lambda k: data[arm][k].get("phase") != "safe"

    stats = {"tau": a.tau, "k": a.k, "window": a.window,
             "hazard_m": a.hazard_m, "n_frames": len(keys),
             "n_hazard": sum(y.values()), "n_hazard_center6m": sum(y_ctr.values()),
             "arms": {}, "by_dataset": {}, "label_swap": {},
             "gate_only": None, "gate_on_budget": None, "eps": {}, "events": {}}

    for name, label in ARMS:
        ph = collections.Counter(data[name][k].get("phase") for k in keys)
        eps = [float((data[name][k].get("risk") or {}).get("epsilon_effective")
                     or (data[name][k].get("risk") or {}).get("epsilon") or 0.05)
               for k in keys]
        stats["arms"][name] = {
            "label": label, "phases": dict(ph),
            "phase_entropy": round(entropy(ph), 4),
            "n_phases": len([v for v in ph.values() if v > 0]),
            "metrics": confusion(keys, y, decide(name)),
            "metrics_center6m": confusion(keys, y_ctr, decide(name)),
            "p_hit0_mean": round(sum(float((data[name][k].get("risk") or {}).get("p_hit0") or 0.0)
                                     for k in keys) / len(keys), 4),
        }
        e_sorted = sorted(eps)
        stats["eps"][name] = {
            "mean": round(sum(eps) / len(eps), 5),
            "median": round(e_sorted[len(e_sorted) // 2], 5),
            "min": round(e_sorted[0], 5), "max": round(e_sorted[-1], 5),
            "frac_below_005": round(sum(1 for e in eps if e < 0.049) / len(eps), 4),
        }
        stats["by_dataset"][name] = {
            ds: confusion([k for k in keys if k[0] == ds], y, decide(name)) for ds in DS}

    # ---------------- 门控单独 / 门控叠加预算
    stats["gate_only"] = confusion(keys, y, gate)
    stats["gate_on_budget"] = confusion(
        keys, y, lambda k: data["kg_sem"][k].get("phase") != "safe" or gate(k))

    # ---------------- 第四臂："仅边界通道"，并入 arms 字典，供四臂表/图使用。
    # 判据是边界门控本身（固定 tau=0.05，不随场景浮动，与"预算维持基线"一致），
    # 不经求解器重新赋相态，因此没有四级相态分布，phases 留空。
    stats["arms"][BOUNDARY_ONLY_KEY] = {
        "label": BOUNDARY_ONLY_LABEL, "phases": None,
        "phase_entropy": None, "n_phases": None,
        "metrics": stats["gate_only"],
        "metrics_center6m": confusion(keys, y_ctr, gate),
        "p_hit0_mean": None,
    }
    # 仅边界通道不改预算，ε 轨迹与"移除知识图谱"（固定基线）相同，直接复用。
    stats["eps"][BOUNDARY_ONLY_KEY] = dict(stats["eps"]["off"])
    stats["by_dataset"][BOUNDARY_ONLY_KEY] = {
        ds: confusion([k for k in keys if k[0] == ds], y, gate) for ds in DS}

    # ---------------- 事件族
    fam = collections.Counter()
    n_ev = []
    ev_frames = 0
    for k in keys:
        kg = ((data["kg_lrp2"][k].get("risk") or {}).get("kg") or {})
        types = kg.get("event_types") or []
        for t in types:
            fam[str(t)] += 1
        n_ev.append(len(types))
        ev_frames += 1 if types else 0
    stats["events"] = {"n_frames_with_event": ev_frames,
                       "frac_frames_with_event": round(ev_frames / len(keys), 4),
                       "events_per_frame": round(sum(n_ev) / len(keys), 3),
                       "by_type": dict(fam.most_common())}
    for name, _ in ARMS:
        edges = collections.Counter()
        for k in keys:
            kg = ((data[name][k].get("risk") or {}).get("kg") or {})
            for kind, c in (kg.get("edges_by_kind") or {}).items():
                edges[str(kind)] += int(c)
        stats["events"].setdefault("edges_by_kind", {})[name] = dict(edges)

    # ---------------- 提前量：危险 episode 起点前是否已告警
    onset = {}
    for name, _ in ARMS:
        hits = total = 0
        leads = []
        for case, v in by_case.items():
            prev = False
            for i, k in enumerate(v):
                if y[k] and not prev:
                    total += 1
                    # 从起点往前找最近的非 safe 帧
                    j = i
                    lead = 0
                    while j >= 0 and data[name][v[j]].get("phase") == "safe":
                        j -= 1
                        lead += 1
                    if j >= 0:
                        hits += 1
                        leads.append(lead)
                prev = y[k]
        onset[name] = {"episodes": total, "alerted_before_or_at": hits,
                       "onset_recall": (round(100.0 * hits / total, 1) if total else None),
                       "mean_lead_frames": (round(sum(leads) / len(leads), 1)
                                            if leads else None)}
    stats["onset_recall"] = onset

    # ---------------- 预警提前量：危险帧之前 lead 帧内是否已告警
    def anticip(arm, lead=12):
        hit = tot = 0
        leads = []
        for case, v in by_case.items():
            flags = [data[arm][k].get("phase") != "safe" for k in v]
            for i, k in enumerate(v):
                if not y[k]:
                    continue
                tot += 1
                j = i
                while j >= 0 and not flags[j]:
                    j -= 1
                if i - j <= lead:
                    hit += 1
                    leads.append(i - j)
        return {"hazard_frames": tot, "caught_within_lead": hit,
                "anticip_recall": (round(100.0 * hit / tot, 1) if tot else None),
                "median_lead_frames": (sorted(leads)[len(leads) // 2] if leads else None)}

    stats["anticipation_lead12"] = {name: anticip(name) for name, _ in ARMS}

    # ---------------- 判决曲线：门控是一条"永不判安全"的否决通道，把它并入
    # 报警分数后，直接比较两个框架在不同误报预算下的召回（ROC 支配性）。
    def detect_score(name):
        out = {}
        for k in keys:
            r = data[name][k].get("risk") or {}
            s = float(r.get("p_hit0") or 0.0)
            if name == "kg_lrp2" and ((r.get("lrp_gate") or {}).get("block")):
                s = 1.0
            out[k] = s
        return out

    def roc(score):
        vals = sorted({v for v in score.values()})
        thr = [max(vals) + 1e-9] + list(reversed(vals))
        pos = [k for k in keys if y[k]]
        neg = [k for k in keys if not y[k]]
        pts = []
        for t in thr:
            fa = 100.0 * sum(1 for k in neg if score[k] > t) / max(1, len(neg))
            rc = 100.0 * sum(1 for k in pos if score[k] > t) / max(1, len(pos))
            pts.append((fa, rc))
        pts.sort()
        env, best = [], 0.0
        for fa, rc in pts:
            best = max(best, rc)
            env.append((fa, best))
        auc = 0.0
        for (x0, y0), (x1, y1) in zip(env, env[1:]):
            auc += 0.5 * (y0 + y1) * (x1 - x0)
        return env, round(auc / 10000.0, 4)

    roc_out, roc_curve = {}, {}
    for name, _ in ARMS:
        env, auc = roc(detect_score(name))
        roc_curve[name] = [[round(fa, 2), round(rc, 2)] for fa, rc in env]
        base_fa = stats["arms"][name]["metrics"]["fa"]
        idx = max([i for i, (fa, _) in enumerate(env) if fa <= base_fa + 1e-9] or [0])
        roc_out[name] = {"auc": auc,
                         "recall_at_fa": {str(f): max([round(rc, 1) for fa, rc in env
                                                       if fa <= f + 1e-9] or [None])
                                          for f in (20, 30, 40, 50)},
                         "op_fa": env[idx][0], "op_recall": env[idx][1]}
    stats["roc"] = roc_out
    roc_curve["auc"] = {name: roc_out[name]["auc"] for name, _ in ARMS}
    roc_curve["op_fa"] = {name: stats["arms"][name]["metrics"]["fa"] for name, _ in ARMS}
    stats["roc_curve"] = roc_curve


    # ---------------- 事件族是否有区分度（AUC of event count -> hazard）
    def auc(score, keys):
        pos = [score[k] for k in keys if y[k]]
        neg = [score[k] for k in keys if not y[k]]
        if not pos or not neg:
            return None
        s = 0.0
        for p in pos:
            for q in neg:
                s += 1.0 if p > q else 0.5 if p == q else 0.0
        return round(s / (len(pos) * len(neg)), 4)

    ev_score = {}
    fam_score = collections.defaultdict(dict)
    for k in keys:
        types = ((data["kg_lrp2"][k].get("risk") or {}).get("kg") or {}).get("event_types") or []
        ev_score[k] = float(len(types))
        for t in ("escalation", "chain_emerges", "edge_birth", "type_flip"):
            fam_score[t][k] = 1.0 if t in types else 0.0
    stats["event_auc"] = {"n_events": auc(ev_score, keys)}
    stats["event_auc"].update({("has_" + t): auc(fam_score[t], keys) for t in fam_score})

    os.makedirs(a.root, exist_ok=True)
    json.dump(stats, open(os.path.join(a.root, "kg_v3_stats.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)

    # 四臂顺序与论文表 4-5 / docs/_sec49.md 一致：无图谱 → 仅边界通道 → 仅预算通道 → 两条通道。
    TABLE_ORDER = ("off", BOUNDARY_ONLY_KEY, "kg_sem", "kg_lrp2")
    lines = ["| 判据配置 | 安全/预警/危险/发生 | 漏危 | 误报 | 精度 | F1 | ε中位 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name in TABLE_ORDER:
        label = stats["arms"][name]["label"]
        m = stats["arms"][name]["metrics"]
        ph = stats["arms"][name]["phases"]
        ph_str = ("%d/%d/%d/%d" % (ph.get("safe", 0), ph.get("warning", 0),
                                   ph.get("danger", 0), ph.get("occurrence", 0))
                  if ph is not None else "—")
        lines.append("| %s | %s | %s | %s | %.1f%% | %.1f | %.4f |" % (
            label, ph_str,
            "-" if m["miss"] is None else "%.1f%%" % m["miss"],
            "-" if m["fa"] is None else "%.1f%%" % m["fa"],
            m["precision"], m["f1"], stats["eps"][name]["median"]))
    open(os.path.join(a.root, "kg_v3_table.md"), "w", encoding="utf-8").write(
        "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nonset recall:", json.dumps(onset, ensure_ascii=False))
    print("eps:", json.dumps(stats["eps"], ensure_ascii=False))
    print("events:", json.dumps(stats["events"], ensure_ascii=False)[:400])
    print("→", os.path.join(a.root, "kg_v3_stats.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
