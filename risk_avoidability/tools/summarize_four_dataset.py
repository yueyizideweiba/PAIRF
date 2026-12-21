#!/usr/bin/env python
"""汇总四数据集实验产物（windows/*.json）→ 表格 + 图。

用法：
    python risk_avoidability/tools/summarize_four_dataset.py \
        --runs risk_avoidability/runs/four-ds/inD \
               risk_avoidability/runs/four-ds/rounD \
               risk_avoidability/runs/four-ds/highD \
               risk_avoidability/runs/four-ds/exiD \
        --out risk_avoidability/runs/four-ds/summary

产物：summary.json / summary.csv / summary.md / summary.png（相态堆叠柱 + ε 轨迹）。
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PHASES = ("safe", "warning", "danger", "occurrence", "impact")


def _rows(run_root):
    out = []
    for p in sorted(glob.glob(os.path.join(run_root, "**", "windows", "*.json"),
                              recursive=True)):
        try:
            with open(p, encoding="utf-8") as fh:
                out.append(json.load(fh))
        except Exception:  # noqa: BLE001
            continue
    return out


def _mean(vals):
    vals = [float(v) for v in vals if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 4) if vals else None


def summarize(run_root):
    rows = _rows(run_root)
    ok = [r for r in rows if r.get("status") == "ok"]
    phases = collections.Counter(str(r.get("phase")) for r in ok)
    labels = collections.Counter(str(r.get("risk_label")) for r in ok)
    eps_chain = []
    for r in ok:
        e = (r.get("risk") or {}).get("epsilon_effective")
        if e is None:
            e = (r.get("risk") or {}).get("epsilon")
        if isinstance(e, (int, float)):
            eps_chain.append((int(r.get("frame", 0)), float(e)))
    eps_chain.sort()
    lrp_ok = collections.Counter()
    for r in ok:
        l = r.get("lrp") or {}
        for k in ("criterion", "forecast", "executable"):
            st = str(l.get("%s_status" % k))
            if st.startswith("ok"):
                lrp_ok[k] += 1
    ctl = [r.get("control") or {} for r in ok]
    ctl_avail = sum(1 for c in ctl if c.get("available"))
    gaps = [c.get("min_gap") for c in ctl if isinstance(c.get("min_gap"), (int, float))]
    kg_events = 0
    kg_types = collections.Counter()
    for r in ok:
        kg = (r.get("risk") or {}).get("kg") or {}
        kg_events += int(kg.get("events") or 0)
        for t in kg.get("event_types") or []:
            kg_types[str(t)] += 1
    pred = [r.get("prediction") or {} for r in ok]
    out = {
        "run": os.path.basename(os.path.normpath(run_root)),
        "n_windows": len(rows), "n_ok": len(ok),
        "status": dict(collections.Counter(str(r.get("status")) for r in rows)),
        "phase_counts": {p: int(phases.get(p, 0)) for p in PHASES},
        "risk_labels": dict(labels),
        "p_hit0_mean": _mean([(r.get("risk") or {}).get("p_hit0") for r in ok]),
        "a_c_mean": _mean([(r.get("risk") or {}).get("a_c") for r in ok]),
        "a_e_mean": _mean([(r.get("risk") or {}).get("a_e") for r in ok]),
        "epsilon_first": (eps_chain[0][1] if eps_chain else None),
        "epsilon_last": (eps_chain[-1][1] if eps_chain else None),
        "epsilon_min": (min(e for _, e in eps_chain) if eps_chain else None),
        "lrp_ok": dict(lrp_ok), "n_lrp_forecast_ok": int(lrp_ok.get("forecast", 0)),
        "n_lrp_executable_ok": int(lrp_ok.get("executable", 0)),
        "control_available": ctl_avail,
        "control_aeb": sum(1 for c in ctl if c.get("aeb")),
        "control_collision": sum(1 for c in ctl if c.get("collision")),
        "min_gap_min": (round(min(gaps), 3) if gaps else None),
        "pred_ade_mean": _mean([p.get("ade") for p in pred]),
        "pred_fde_mean": _mean([p.get("fde") for p in pred]),
        "p_unknown_mean": _mean([p.get("p_unknown") for p in pred]),
        "kg_events": kg_events, "kg_event_types": dict(kg_types),
        "epsilon_chain": eps_chain,
    }
    return out


def to_csv(rows, path):
    keys = [k for k in rows[0] if k not in ("epsilon_chain", "phase_counts",
                                            "risk_labels", "lrp_ok", "status",
                                            "kg_event_types")]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys + ["phase_counts_json"])
        w.writeheader()
        for r in rows:
            d = {k: r.get(k) for k in keys}
            d["phase_counts_json"] = json.dumps(r["phase_counts"], ensure_ascii=False)
            w.writerow(d)


def to_md(rows, path):
    lines = ["| 数据集 | 窗口 | 相态(safe/warn/danger/occ/impact) | p_hit0 | ε 首→末(min) "
             "| LRP forecast/executable 可用 | 闭环 | AEB | 碰撞 | 最小间距 | KG 事件 | 预测 ADE",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        pc = r["phase_counts"]
        lines.append("| %s | %d | %d/%d/%d/%d/%d | %s | %s→%s (%s) | %d/%d | %d | %d | %d | %s | %d | %s |" % (
            r["run"], r["n_ok"], pc["safe"], pc["warning"], pc["danger"],
            pc["occurrence"], pc["impact"], r["p_hit0_mean"],
            r["epsilon_first"], r["epsilon_last"], r["epsilon_min"],
            r["n_lrp_forecast_ok"], r["n_lrp_executable_ok"],
            r["control_available"], r["control_aeb"], r["control_collision"],
            r["min_gap_min"], r["kg_events"], r["pred_ade_mean"]))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["run"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    bottom = [0] * len(rows)
    colors = {"safe": "#4ade80", "warning": "#fbbf24", "danger": "#fb923c",
              "occurrence": "#ef4444", "impact": "#7f1d1d"}
    for p in PHASES:
        vals = [r["phase_counts"].get(p, 0) for r in rows]
        axes[0].bar(names, vals, bottom=bottom, label=p, color=colors[p])
        bottom = [b + v for b, v in zip(bottom, vals)]
    axes[0].set_title("phase distribution (per dataset, n=%d windows)"
                      % max(r["n_ok"] for r in rows))
    axes[0].set_ylabel("windows")
    axes[0].legend(fontsize=8)
    for r in rows:
        ch = r["epsilon_chain"]
        if ch:
            axes[1].plot([f for f, _ in ch], [e for _, e in ch], marker=".", label=r["run"])
    axes[1].set_title("effective epsilon over frames")
    axes[1].set_xlabel("frame")
    axes[1].set_ylabel("epsilon_eff")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="输出前缀（不带扩展名）")
    args = ap.parse_args()
    rows = [summarize(r) for r in args.runs]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)
    to_csv(rows, args.out + ".csv")
    to_md(rows, args.out + ".md")
    try:
        plot(rows, args.out + ".png")
    except Exception as exc:  # noqa: BLE001
        print("plot failed:", repr(exc))
    print(json.dumps([{k: v for k, v in r.items() if k != "epsilon_chain"}
                      for r in rows], ensure_ascii=False, indent=2))
    print("written", args.out + ".{json,csv,md,png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
