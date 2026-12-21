#!/usr/bin/env python
"""对比 KG 开/关两组窗口结果，产出可写进论文的指标。

输入：`tools/run_kg_cases.py` 的产物
    runs/kg_cases/off/<ds>/r<rec>_e<ego>/windows/*.json
    runs/kg_cases/kg /<ds>/r<rec>_e<ego>/windows/*.json

输出：终端 markdown + `compare.json`，包含

  1. 相态迁移矩阵：同一帧在 KG 关与 KG 开下的相态，行=关、列=开；
  2. ε 轨迹统计：中位、最小、低于策略基线的帧占比、触及地板（0.01）的帧占比；
  3. 事件统计：四族事件（拓扑/感知/度量/类型翻转）计数与触发帧数；
  4. 判据变化归因：相态改变且 ε 确实变紧的帧数，与 ε 未变而相态改变的帧数
     （后者说明差异来自求解路径而非 KG，必须单独查）。

用法：
    python tools/compare_kg.py --root runs/kg_cases
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics
import sys

PHASES = ("safe", "warning", "danger", "occurrence", "impact")
SEVERITY = {p: i for i, p in enumerate(PHASES)}


def rows(cond_root):
    out = {}
    for p in sorted(glob.glob(os.path.join(cond_root, "**", "windows", "*.json"),
                              recursive=True)):
        try:
            with open(p, encoding="utf-8") as fh:
                r = json.load(fh)
        except Exception:
            continue
        if r.get("status") != "ok":
            continue
        rel = os.path.relpath(p, cond_root).split(os.sep)
        case = "%s/%s" % (rel[0], rel[1])
        out[(case, int(r.get("frame", -1)))] = r
    return out


def epsilon_of(r):
    risk = r.get("risk") or {}
    for k in ("epsilon_effective", "epsilon"):
        v = risk.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def kg_of(r):
    return (r.get("risk") or {}).get("kg") or {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/kg_cases")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    off, kg = rows(os.path.join(a.root, "off")), rows(os.path.join(a.root, "kg"))
    if not off or not kg:
        print("缺一组结果：off=%d kg=%d" % (len(off), len(kg)), file=sys.stderr)
        return 2

    keys = sorted(set(off) & set(kg))
    if not keys:
        print("两组没有可对齐的帧，检查两条命令的 --start/--stride/--frames", file=sys.stderr)
        return 2

    confusion = collections.Counter()
    eps_off, eps_kg = [], []
    flips_tight, flips_other = [], []
    ev_types = collections.Counter()
    ev_frames = 0
    resolved = 0
    by_case = collections.defaultdict(lambda: collections.Counter())

    for k in keys:
        o, g = off[k], kg[k]
        case, frame = k
        po, pg = str(o.get("phase")), str(g.get("phase"))
        confusion[(po, pg)] += 1
        eo, eg = epsilon_of(o), epsilon_of(g)
        if eo is not None:
            eps_off.append(eo)
        if eg is not None:
            eps_kg.append(eg)
        info = kg_of(g)
        n_ev = int(info.get("events") or 0)
        if n_ev:
            ev_frames += 1
        for t in (info.get("event_types") or []):
            ev_types[str(t)] += 1
        if info.get("resolved"):
            resolved += 1
        if po != pg:
            by_case[case]["flip"] += 1
            if eo is not None and eg is not None and eg < eo - 1e-9:
                flips_tight.append((case, frame, po, pg, eo, eg))
                by_case[case]["flip_tight"] += 1
            else:
                flips_other.append((case, frame, po, pg, eo, eg))
                by_case[case]["flip_other"] += 1
        by_case[case]["n"] += 1

    def stat(v):
        if not v:
            return "—"
        return "中位 %.4f / 最小 %.4f / <0.05 占 %.1f%% / ≤0.011 占 %.1f%%" % (
            statistics.median(v), min(v),
            100.0 * sum(1 for x in v if x < 0.05 - 1e-9) / len(v),
            100.0 * sum(1 for x in v if x <= 0.011) / len(v))

    print("对齐帧数 %d" % len(keys))
    print()
    print("## 相态迁移（行=KG 关，列=KG 开）")
    print("| 关\\开 | " + " | ".join(PHASES) + " |")
    print("|---" * (len(PHASES) + 1) + "|")
    for p in PHASES:
        cells = [str(confusion.get((p, q), 0)) for q in PHASES]
        if any(c != "0" for c in cells):
            print("| %s | %s |" % (p, " | ".join(cells)))
    print()
    print("ε（关）：%s" % stat(eps_off))
    print("ε（开）：%s" % stat(eps_kg))
    print("KG 触发事件的帧 %d（%.1f%%），求解器被 ε 收紧后重解的帧 %d" % (
        ev_frames, 100.0 * ev_frames / len(keys), resolved))
    print("事件类型：%s" % (dict(ev_types) or "无"))
    print()
    print("相态改变 %d 帧，其中 ε 确实变紧 %d 帧，ε 未变 %d 帧" % (
        len(flips_tight) + len(flips_other), len(flips_tight), len(flips_other)))
    if flips_other:
        print("  ε 未变而相态改变的前 8 例（应当为空；非空说明两条路径还有别的差异）：")
        for case, frame, po, pg, eo, eg in flips_other[:8]:
            print("    %s f%d %s→%s (ε %.4f→%.4f)" % (case, frame, po, pg, eo or -1, eg or -1))
    print()
    print("## 分案例")
    print("| 案例 | 帧 | 相态改变 | 其中 ε 变紧 |")
    print("|---|---|---|---|")
    for case in sorted(by_case):
        c = by_case[case]
        print("| %s | %d | %d | %d |" % (case, c["n"], c["flip"], c["flip_tight"]))

    out = a.out or os.path.join(a.root, "compare.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({
            "n_frames": len(keys),
            "confusion": {"%s->%s" % k: v for k, v in confusion.items()},
            "epsilon_off": {"median": statistics.median(eps_off) if eps_off else None,
                            "min": min(eps_off) if eps_off else None},
            "epsilon_kg": {"median": statistics.median(eps_kg) if eps_kg else None,
                           "min": min(eps_kg) if eps_kg else None},
            "event_frames": ev_frames, "resolved": resolved,
            "event_types": dict(ev_types),
            "flips": len(flips_tight) + len(flips_other),
            "flips_tight": len(flips_tight), "flips_other": len(flips_other),
            "by_case": {k: dict(v) for k, v in by_case.items()},
        }, fh, ensure_ascii=False, indent=2)
    print("\n→", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
