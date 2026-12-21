# -*- coding: utf-8 -*-
"""统一指标（Stage 7）：预测 / 风险相态 / 时间(LRP 分口径) / 控制 / 效率。

原则
----
* 所有指标来自逐窗口结果；缺失/样本不足 → `None + reason`，不写 0；
* 分母必须显式；比例给 Wilson 95% 区间与 n；
* **按 (dataset, method) 分组**：同一窗口的不同方法不能互相充样本；
* LRP 的 criterion/forecast/executable/gt 分开统计，禁止混合求均值；
* 无碰撞且无构造风险 ≠ 规避成功；GT 未碰撞率与方法规避成功率分开命名。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

METRICS_VERSION = "experiment-metrics/1.1.0"


class MetricError(ValueError):
    pass


def wilson(k: int, n: int, z: float = 1.96) -> Optional[Dict[str, float]]:
    if n <= 0:
        return None
    p = float(k) / float(n)
    d = 1.0 + z * z / n
    c = p + z * z / (2.0 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n))
    return {"rate": round(p, 6), "lo": round(max(0.0, (c - h) / d), 6),
            "hi": round(min(1.0, (c + h) / d), 6), "n": int(n)}


def mass_error(p_known: float, p_unknown: float) -> float:
    return abs(float(sum(p_known)) + float(p_unknown) - 1.0) if isinstance(p_known, (list, tuple)) \
        else abs(float(p_known) + float(p_unknown) - 1.0)


def check_mass_conservation(p_known, p_unknown: float, atol: float = 1e-6) -> None:
    err = mass_error(p_known, p_unknown)
    if err > atol:
        raise MetricError("unknown_mass_not_conserved：|Σp+p_u−1|=%.3e > %.1e" % (err, atol))


def _mean(vals: Sequence[float]) -> Optional[float]:
    v = [float(x) for x in vals if x is not None]
    return None if not v else round(sum(v) / len(v), 6)


def _median(vals: Sequence[float]) -> Optional[float]:
    v = sorted(float(x) for x in vals if x is not None)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def _p95(vals: Sequence[float]) -> Optional[float]:
    v = sorted(float(x) for x in vals if x is not None)
    if not v:
        return None
    k = min(len(v) - 1, int(math.ceil(0.95 * len(v))) - 1)
    return round(v[k], 6)


def prediction_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "ok" and r.get("prediction")]
    if not ok:
        return {"available": False, "reason": "no_ok_windows", "n": 0}
    ade = [r["prediction"].get("ade") for r in ok]
    fde = [r["prediction"].get("fde") for r in ok]
    miss = [r["prediction"].get("miss") for r in ok if r["prediction"].get("miss") is not None]
    nll = [r["prediction"].get("nll") for r in ok if r["prediction"].get("nll") is not None]
    cov = [r["prediction"].get("coverage") for r in ok if r["prediction"].get("coverage") is not None]
    pu = [r["prediction"].get("p_unknown") for r in ok if r["prediction"].get("p_unknown") is not None]
    me = [r["prediction"].get("mass_error") for r in ok
          if r["prediction"].get("mass_error") is not None]
    return {"available": True, "n": len(ok),
            "ade": {"mean": _mean(ade), "median": _median(ade)},
            "fde": {"mean": _mean(fde), "median": _median(fde)},
            "miss_rate": (None if not miss else
                          {"rate": round(sum(miss) / len(miss), 6), "n": len(miss)}),
            "nll": None if not nll else {"mean": _mean(nll), "n": len(nll)},
            "coverage": None if not cov else {"mean": _mean(cov), "n": len(cov)},
            "unknown_mass": None if not pu else {"mean": _mean(pu), "n": len(pu)},
            "mass_conservation_max_error": None if not me else round(max(me), 9)}


def risk_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    labeled = [r for r in rows if r.get("status") == "ok" and r.get("risk_label") in
               ("risk", "no_risk", "censored")]
    risk = [r for r in labeled if r["risk_label"] == "risk" and r.get("collision") is not None]
    safe = [r for r in labeled if r["risk_label"] == "no_risk" and r.get("collision") is not None]
    out: Dict[str, Any] = {"available": bool(labeled), "n_labeled": len(labeled),
                           "n_risk": len(risk), "n_no_risk": len(safe),
                           "n_censored": sum(1 for r in labeled if r["risk_label"] == "censored")}
    if not labeled:
        out["reason"] = "no_labeled_windows"
        return out
    if risk:
        # GT 里“没撞”只是数据事实，不是这个方法的规避能力；单独命名。
        k_gt = sum(1 for r in risk if not r["collision"])
        out["gt_no_collision_rate"] = wilson(k_gt, len(risk))
        out["gt_collision_rate_on_risk"] = wilson(len(risk) - k_gt, len(risk))
        # 只有真正跑过闭环控制、且记录到 collision 的行才算“规避成功”。
        ctrl = [r for r in risk
                if isinstance(r.get("control"), dict)
                and r["control"].get("collision") is not None]
        if ctrl:
            out["avoidance_success"] = wilson(
                sum(1 for r in ctrl if not r["control"]["collision"]), len(ctrl))
            out["avoidance_success_source"] = "closed_loop_control"
            out["closed_loop_n"] = len(ctrl)
        else:
            out["avoidance_success"] = None
            out["avoidance_success_reason"] = (
                "open_loop_no_control：预测/求解未执行控制，GT 未碰撞率不能算规避成功")
    else:
        out["avoidance_success"] = None
        out["avoidance_success_reason"] = "no_risk_samples：无风险样本不计算规避成功率"
    if safe:
        out["safe_passage"] = wilson(sum(1 for r in safe if not r["collision"]), len(safe))
    else:
        out["safe_passage"] = None
        out["safe_passage_reason"] = "no_no_risk_samples"
    phased = [r for r in risk if r.get("phase")]
    if phased:
        fp = sum(1 for r in phased if r["phase"] != "safe" and not r["collision"])
        fn = sum(1 for r in phased if r["phase"] == "safe" and r["collision"])
        out["false_positive"] = wilson(fp, len(phased))
        out["false_negative"] = wilson(fn, len(phased))
        out["phase_counts"] = {p: sum(1 for r in phased if r["phase"] == p)
                               for p in ("safe", "warning", "danger", "occurrence", "impact")}
    ac = [r["risk"].get("a_c") for r in risk if r.get("risk")
          and r["risk"].get("a_c") is not None]
    ae = [r["risk"].get("a_e") for r in risk if r.get("risk")
          and r["risk"].get("a_e") is not None]
    out["a_c"] = None if not ac else {
        "mean": _mean(ac), "median": _median(ac),
        "p05": round(sorted(float(x) for x in ac)[max(0, int(0.05 * len(ac)) - 1)], 6)}
    out["a_e"] = None if not ae else {"mean": _mean(ae), "median": _median(ae)}
    resid = [float(r["risk"]["residual"]["R"]) for r in labeled
             if isinstance(r.get("risk"), dict)
             and isinstance(r["risk"].get("residual"), dict)
             and r["risk"]["residual"].get("R") is not None]
    out["residual_R"] = None if not resid else {
        "mean": _mean(resid), "max": round(max(resid), 6), "n": len(resid),
        "note": "R=α·P_hit(u_e*)·S；只统计可估样本（纯未知质量时记 unavailable）"}
    conf = [float(r["risk"]["confidence"]["value"]) for r in labeled
            if isinstance(r.get("risk"), dict)
            and isinstance(r["risk"].get("confidence"), dict)
            and r["risk"]["confidence"].get("value") is not None]
    out["confidence"] = None if not conf else {"mean": _mean(conf), "n": len(conf),
                                               "note": "预测置信度×(1−附着利用率)"}
    return out


def lrp_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    views = ("criterion", "forecast", "executable")
    out: Dict[str, Any] = {"available": False, "views": {}}
    for v in views:
        vals, errs, abstain, n = [], [], 0, 0
        for r in rows:
            if r.get("status") != "ok":
                continue
            l = r.get("lrp") or {}
            n += 1
            if l.get("%s_status" % v) in ("abstain", "censored", "impact_first",
                                          "unavailable", None):
                abstain += 1
                continue
            f = l.get(v)
            g = l.get("gt")
            if f is None:
                abstain += 1
                continue
            vals.append(float(f))
            if g is not None:
                errs.append(float(f) - float(g))
        view = {"n": n, "n_values": len(vals),
                "abstain_or_null": abstain,
                "abstain_rate": None if n == 0 else round(abstain / n, 6),
                "mean": _mean(vals), "median": _median(vals)}
        if errs:
            view["mae_vs_gt"] = _mean([abs(x) for x in errs])
            view["bias_vs_gt"] = _mean(errs)
            view["n_err"] = len(errs)
        else:
            view["mae_vs_gt"] = None
            view["mae_reason"] = "no_gt_or_no_values"
        out["views"][v] = view
    out["available"] = any(v["n"] for v in out["views"].values())
    out["note"] = "criterion/forecast/executable 分口径统计，不混合求均值"
    corrected = [r for r in rows
                 if isinstance((r.get("lrp") or {}).get("corrected"), dict)]
    out["corrected"] = {"n": len(corrected),
                        "available": bool(corrected),
                        "note": "occurrence 兑现后用历史误差校正的 p10/p50/p90（只作后验执行口径）"}
    return out


def control_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    c = [r["control"] for r in rows if r.get("status") == "ok" and r.get("control")
         and r["control"].get("available") is not False]
    if not c:
        return {"available": False, "reason": "no_control_rows", "n": 0}
    jerk = [x.get("max_jerk") for x in c if x.get("max_jerk") is not None]
    decel = [x.get("max_decel") for x in c if x.get("max_decel") is not None]
    util = [x.get("friction_p95") for x in c if x.get("friction_p95") is not None]
    gap = [x.get("min_gap") for x in c if x.get("min_gap") is not None]
    aeb = sum(1 for x in c if x.get("aeb"))
    asm = sum(1 for x in c if x.get("asm"))
    roll = sum(1 for x in c if x.get("rollback"))
    coll = sum(1 for x in c if x.get("collision"))
    return {"available": True, "n": len(c),
            "max_jerk": None if not jerk else max(jerk),
            "max_decel": None if not decel else max(decel),
            "friction_p95": _p95(util),
            "min_gap": None if not gap else min(gap),
            "aeb_trigger_rate": wilson(aeb, len(c)),
            "asm_trigger_rate": wilson(asm, len(c)),
            "rollback_rate": wilson(roll, len(c)),
            "closed_loop_collision_rate": wilson(coll, len(c))}


def efficiency_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    t = [r["timing_ms"] for r in rows if r.get("timing_ms")]
    if not t:
        return {"available": False, "reason": "no_timing"}
    def agg(key):
        v = [x.get(key) for x in t if x.get(key) is not None]
        return None if not v else {"mean": _mean(v), "sum": round(sum(v), 3), "n": len(v)}
    return {"available": True,
            "predict_ms": agg("predict_ms"), "solve_ms": agg("solve_ms"),
            "kg_ms": agg("kg_ms"), "mpc_ms": agg("mpc_ms"),
            "total_ms": agg("total_ms"),
            "memory_mb": agg("memory_mb"),
            "note": "memory 仅在可获取时记录（resource.getrusage），否则 null"}


def _method_block(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {"prediction": prediction_summary(rows),
            "risk": risk_summary(rows),
            "lrp": lrp_summary(rows),
            "control": control_summary(rows),
            "efficiency": efficiency_summary(rows),
            "n_rows": len(rows),
            "n_windows": len({str(r.get("window_id")) for r in rows})}


def aggregate(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """按 (dataset, method) 分组；同一窗口的多个方法不得互相充样本。"""
    by_key: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in rows:
        by_key.setdefault((str(r.get("dataset")), str(r.get("method"))), []).append(r)
    per_dataset: Dict[str, Any] = {}
    for (ds, method), rs in sorted(by_key.items()):
        block = per_dataset.setdefault(ds, {"n_windows": 0, "methods": {}})
        block["methods"][method] = _method_block(rs)
    for ds in per_dataset:
        per_dataset[ds]["n_windows"] = len({
            str(r.get("window_id")) for r in rows if str(r.get("dataset")) == ds})
    methods = sorted({str(r.get("method")) for r in rows})
    overall = {m: _method_block([r for r in rows if str(r.get("method")) == m])
               for m in methods}
    return {"schema_version": METRICS_VERSION,
            "n_windows": len(rows),
            "n_windows_unique": len({str(r.get("window_id")) for r in rows}),
            "datasets": per_dataset,
            "methods": methods,
            "overall": overall}


def to_csv(report: Dict[str, Any]) -> str:
    lines = ["dataset,method,metric,value,n,lo,hi,reason"]

    def _v(x):
        return "" if x is None else str(x)

    for ds, block in sorted((report.get("datasets") or {}).items()):
        for method, mb in sorted((block.get("methods") or {}).items()):
            for section in ("prediction", "risk", "lrp", "control", "efficiency"):
                b = mb.get(section) or {}
                if not b.get("available", False):
                    lines.append("%s,%s,%s.available,False,,,%s"
                                 % (ds, method, section, _v(b.get("reason"))))
                    continue
                for k, v in b.items():
                    if isinstance(v, dict) and "rate" in v:
                        lines.append("%s,%s,%s.%s,%s,%s,%s,%s"
                                     % (ds, method, section, k, v["rate"],
                                        v.get("n"), v.get("lo"), v.get("hi")))
                    elif isinstance(v, dict) and ("mean" in v or "median" in v):
                        lines.append("%s,%s,%s.%s,%s,%s,,"
                                     % (ds, method, section, k,
                                        _v(v.get("mean")), _v(v.get("n", ""))))
                    elif isinstance(v, (int, float, str)) and k not in ("phase_counts",):
                        lines.append("%s,%s,%s.%s,%s,,,"
                                     % (ds, method, section, k, _v(v)))
    return "\n".join(lines) + "\n"
