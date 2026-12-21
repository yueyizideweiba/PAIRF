#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全帧消融：在 12 个风险富集案例的全部采样帧（125 帧/案例，stride 2，
共 1500 帧）上逐个移除组件，并把知识图谱的边界门控作为单独一行放进同一张表。

与旧 `ablation_study.py` 的区别
--------------------------------
* 旧版每个数据集只取 20 个窗口（样本量 80），且不经过知识图谱；
* 新版用与 4.9 节配对实验完全相同的 12 个案例、1500 帧，因此知识图谱可以
  作为同一张表里的一行，而不是另起一张协议不同的表；
* 增加与车道感知近碰标签（未来 3 s 面间距 <1 m）比较的漏危率与误报率。

变体
----
    Full (ours)               QTP + 共形 + 解析 + 可达集 + 边界门控
    Full − boundary gate      同上，去掉知识图谱的边界通道
    w/o QTP                   改匀速预测
    w/o conformal             去掉共形校准
    w/o analytic (MC)         改抽样估计
    w/o reachability r_u      模态外风险改上界

用法（按案例分批，单案例 125 帧约 3–5 分钟）：
    python tools/ablation_full.py --cases highD:6:908 --out runs/ablation/full_highD6_908.json
    python tools/ablation_full.py --merge runs/ablation/full_*.json --out runs/ablation/ablation_full.json
"""
from __future__ import annotations

import argparse
import collections
import copy
import dataclasses
import glob
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402
from experiments.prediction import conformal as CF  # noqa: E402
from experiments.prediction.baselines import predict_baseline  # noqa: E402
from experiments.solver import action_conditioned_solver as ACS  # noqa: E402

PARAMS = {"mu": 0.8, "t_react": 0.7, "jerk_mps3": 20.0, "cap_brake_mps2": 7.75,
          "cap_lat_mps2": 7.75, "lateral_clearance_margin_m": 0.2}
HORIZON, DT, EPS, MAXP = 3.0, 0.2, 0.05, 5
RADIUS_M = 60.0          # 与 runner 的 PARTICIPANT_RADIUS_M 一致

VARIANTS = (
    ("Full (ours)", dict(pred="qtp", conf=True, est="analytic", unk="reachability", gate=True)),
    ("Full − boundary gate", dict(pred="qtp", conf=True, est="analytic", unk="reachability", gate=False)),
    ("w/o QTP (CV pred.)", dict(pred="cv", conf=True, est="analytic", unk="reachability", gate=True)),
    ("w/o conformal", dict(pred="qtp", conf=False, est="analytic", unk="reachability", gate=True)),
    ("w/o analytic (MC)", dict(pred="qtp", conf=True, est="mc", unk="reachability", gate=True)),
    ("w/o reachability r_u", dict(pred="qtp", conf=True, est="analytic", unk="upper_bound", gate=True)),
)


def entropy(counts):
    n = sum(counts.values())
    if n == 0:
        return 0.0
    ps = [v / n for v in counts.values() if v > 0]
    if len(ps) <= 1:
        return 0.0
    return float(-sum(p * math.log(p) for p in ps) / math.log(5))


def load_labels(path):
    if not os.path.isfile(path):
        return {}
    d = json.load(open(path, encoding="utf-8"))
    return {ds: {k: {int(f): v for f, v in fr.items()} for k, fr in cases.items()}
            for ds, cases in d.items()}


GATE_TAU, GATE_K, GATE_W = 0.05, 2, 3  # 与 runner 的方法默认值一致
ALL_FRAMES = False
GATE_SRC = "mass"  # mass: lrp_probability（越界模态质量，与 ε 同级）;
                   # any:  lrp_any（存在任一越界模态对，用于对照）


def gate_of(prob_hist, frame, k=None, w=None, tau=None):
    k = GATE_K if k is None else k
    w = GATE_W if w is None else w
    tau = GATE_TAU if tau is None else tau
    frames = sorted(f for f in prob_hist if f <= frame)[-w:]
    hits = sum(1 for f in frames if prob_hist[f] > tau)
    return {"block": bool(hits >= k), "hits": hits, "window": len(frames),
            "tau": tau, "k": k, "probability": float(prob_hist.get(frame, 0.0))}


def run_case(case, qtp, cal_q, cal_c, cfg, labels, dump=False):
    ds, rid, ego, start = case["dataset"], int(case["recording"]), int(case["ego"]), int(case["start"])
    ddir = REG.resolve_data_dir(ds, cfg)
    fps = float(case.get("fps") or 25.0)
    fut = int(round(HORIZON * fps))
    if ALL_FRAMES:
        frames = sorted(labels.get(ds, {}).get("r%d_%d" % (rid, ego), {}).keys())
    else:
        frames = list(range(start, start + int(case["frames"]), 2))[:125]
    acc = {name: {"phases": collections.Counter(), "phits": [], "aes": [],
                  "seeds": [], "tp": 0, "fp": 0, "fn": 0, "tn": 0}
           for name, _ in VARIANTS}
    rows_out = []
    prob_hist = {}
    for f in frames:
        try:
            win = LA.build_window(ds, rid, f, ego, history_frames=12, future_frames=fut,
                                  data_dir=ddir, config=cfg, require_future=False)
        except Exception:  # noqa: BLE001
            continue
        ctx = win.online_context()
        est = (ctx.tracks.get(ego) or {}).get(f)
        if est is None:
            continue
        near = []
        for t in ctx.track_ids:
            st = (ctx.tracks.get(int(t)) or {}).get(f)
            if st is None or int(t) == ego:
                continue
            near.append((math.hypot(st.position[0] - est.position[0],
                                    st.position[1] - est.position[1]), int(t)))
        pids = [t for d, t in sorted(near) if d <= RADIUS_M][:MAXP]
        if not pids:
            continue
        Bq, Bc, Bcv = {}, {}, {}
        ok = True
        try:
            bq_ego = qtp.predict(ctx)
            # apply_to_batch 是**原地**改 sigma/cov/meta；不深拷贝的话
            # Bq 与 Bc 会指向同一个对象，"w/o conformal" 那一行就退化成
            # "有 conformal"，消融结论会凭空消失。
            bc_ego, _ = CF.apply_to_batch(copy.deepcopy(bq_ego), cal_q, group=ds)
        except Exception:  # noqa: BLE001
            continue
        for p in pids:
            c2 = dataclasses.replace(ctx, ego_id=int(p))
            try:
                bq = qtp.predict(c2)
                bc = predict_baseline(c2, model_type="cv_baseline",
                                      horizon_s=HORIZON, dt=DT)
            except Exception:  # noqa: BLE001
                ok = False
                break
            Bq[int(p)] = bq
            Bcv[int(p)] = bc
            bcal, _ = CF.apply_to_batch(copy.deepcopy(bq), cal_q, group=ds)
            Bc[int(p)] = bcal
        if not ok:
            continue
        Bq[ego] = bq_ego
        Bc[ego] = bc_ego
        # 求解只喂其他参与者；ego 批次只用于边界门控，避免 ego 被当成"他人"。
        gate = None
        try:
            from experiments.outputs import physical_lrp as PL
            phys = PL.compute(ctx, Bc, dt=DT, lane_aware=True)
            prob_hist[f] = float(phys.get("lrp_probability" if GATE_SRC == "mass"
                                          else "lrp_any") or 0.0)
            gate = gate_of(prob_hist, f)
        except Exception:  # noqa: BLE001
            gate = None
        lab = labels.get(ds, {}).get("r%d_%d" % (rid, ego), {}).get(f)
        if isinstance(lab, dict):
            hazard = bool(int(lab.get("haz", 0)))
        else:
            hazard = bool(lab is not None and lab < 1.0)
        row = {"frame": f, "hazard": int(hazard), "lrp": round(float(prob_hist.get(f, 0.0)), 4),
               "phase": {}, "p_hit0": {}}
        for name, v in VARIANTS:
            if v["pred"] == "qtp":
                B = {p: b for p, b in (Bc if v["conf"] else Bq).items() if p != ego}
            else:
                B = {p: b for p, b in Bcv.items() if p != ego}
            try:
                r = ACS.solve(ctx, B, PARAMS, horizon_s=HORIZON, dt=DT, epsilon=EPS,
                              samples_per_mode=4, min_samples=1, seed=0,
                              estimator=v["est"], unknown_policy=v["unk"],
                              lrp_gate=(gate if v["gate"] else None))
            except Exception:  # noqa: BLE001
                continue
            row["phase"][name] = r.phase
            row["p_hit0"][name] = round(float(r.p_hit0), 4)
            a = acc[name]
            a["phases"][r.phase] += 1
            a["phits"].append(r.p_hit0)
            a["aes"].append(r.a_e)
            alert = r.phase != "safe"
            if alert and hazard:
                a["tp"] += 1
            elif alert:
                a["fp"] += 1
            elif hazard:
                a["fn"] += 1
            else:
                a["tn"] += 1
            if v["est"] == "mc" and len(a["seeds"]) < 30:
                ss = []
                for sd in range(3):
                    try:
                        ss.append(ACS.solve(ctx, B, PARAMS, horizon_s=HORIZON, dt=DT,
                                            epsilon=EPS, samples_per_mode=4, min_samples=1,
                                            seed=sd, estimator="mc",
                                            unknown_policy=v["unk"],
                                            lrp_gate=(gate if v["gate"] else None)).p_hit0)
                    except Exception:  # noqa: BLE001
                        pass
                if len(ss) > 1:
                    a["seeds"].append(float(np.std(ss)))
            elif len(a["seeds"]) < 30:
                a["seeds"].append(0.0)
        if dump:
            rows_out.append(row)

    out = {}
    for name, _ in VARIANTS:
        a = acc[name]
        n = sum(a["phases"].values())
        if not n:
            continue
        tp, fp, fn, tn = a["tp"], a["fp"], a["fn"], a["tn"]
        out[name] = {
            "phases": dict(a["phases"]), "n": n,
            "phase_entropy": round(entropy(a["phases"]), 4),
            "n_phases": len([k for k, v in a["phases"].items() if v > 0]),
            "mean_p_hit0": round(float(np.mean(a["phits"])), 4) if a["phits"] else None,
            "mean_a_e": round(float(np.mean(a["aes"])), 4) if a["aes"] else None,
            "seed_std": round(float(np.mean(a["seeds"])), 4) if a["seeds"] else None,
            "miss": round(100.0 * fn / max(1, tp + fn), 2),
            "fa": round(100.0 * fp / max(1, fp + tn), 2),
            "recall": round(100.0 * tp / max(1, tp + fn), 2),
            "precision": round(100.0 * tp / max(1, tp + fp), 2),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
    res = {"case": "r%d_%d" % (rid, ego), "dataset": ds, "frames": len(frames),
           "start": start, "variants": out}
    if dump:
        res["rows"] = rows_out
    return res


def main() -> int:
    global GATE_TAU, GATE_K, GATE_W, GATE_SRC, ALL_FRAMES
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="all", help="ds:rec:ego 逗号分隔，或 all")
    ap.add_argument("--datasets", nargs="+", default=["highD", "exiD", "inD", "rounD"])
    ap.add_argument("--checkpoint", default="runs/models/qtp.pt")
    ap.add_argument("--conformal-qtp", default="runs/models/conformal_qtp.json")
    ap.add_argument("--conformal-cv", default="runs/models/conformal_cv.json")
    ap.add_argument("--labels", default="runs/kg_cases/labels_lane.json")
    ap.add_argument("--out", default="runs/ablation/full.json")
    ap.add_argument("--merge", nargs="*", default=None)
    ap.add_argument("--gate-tau", type=float, default=GATE_TAU)
    ap.add_argument("--gate-k", type=int, default=GATE_K)
    ap.add_argument("--gate-window", type=int, default=GATE_W)
    ap.add_argument("--gate-source", choices=("any", "mass"), default=GATE_SRC)
    ap.add_argument("--all-frames", action="store_true",
                    help="每个案例跑标签覆盖的全部帧（案例段），而不是 125 帧窗口")
    ap.add_argument("--variants", nargs="*", default=None,
                    help="只跑名字包含这些子串的变体（默认全部 6 个）")
    ap.add_argument("--dump-frames", action="store_true",
                    help="逐帧保存 hazard/lrp/phase，便于做事件级与提前量分析")
    a = ap.parse_args()

    if a.merge:
        return merge(a.merge, a.out)
    global ALL_FRAMES
    GATE_TAU, GATE_K, GATE_W = a.gate_tau, a.gate_k, a.gate_window
    ALL_FRAMES = bool(a.all_frames)
    GATE_SRC = a.gate_source
    cfg = C.load_config()
    from experiments.prediction.predictor_qtp import PredictorQTP
    qtp = PredictorQTP(a.checkpoint, horizon_s=HORIZON, dt=DT, max_hist=12)
    cal_q = CF.load(a.conformal_qtp)
    cal_c = CF.load(a.conformal_cv)
    labels = load_labels(a.labels)
    if a.variants:
        global VARIANTS
        VARIANTS = tuple((n, v) for n, v in VARIANTS
                         if any(sub in n for sub in a.variants))

    cases = []
    for ds in a.datasets:
        doc = json.load(open(os.path.join(ROOT, "runs", "paper", "cases_%s.json" % ds),
                             encoding="utf-8"))
        for c in doc["picked"]:
            cases.append({"dataset": ds, "recording": int(c["recording"]),
                          "ego": int(c["ego"]), "start": int(c["start"]),
                          "frames": 250, "fps": 25.0})
    if a.cases != "all":
        want = set(a.cases.split(","))
        cases = [c for c in cases
                 if "%s:%d:%d" % (c["dataset"], c["recording"], c["ego"]) in want]

    results = []
    for c in cases:
        r = run_case(c, qtp, cal_q, cal_c, cfg, labels, dump=a.dump_frames)
        results.append(r)
        print("%s %s frames=%d" % (r["dataset"], r["case"], r["frames"]), flush=True)
        for name, _ in VARIANTS:
            v = r["variants"].get(name)
            if v:
                print("   %-22s n=%-4d ent=%.3f phases=%d miss=%.1f fa=%.1f"
                      % (name, v["n"], v["phase_entropy"], v["n_phases"],
                         v["miss"], v["fa"]), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    json.dump({"per_case": results}, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("→", a.out)
    return 0







def merge(paths, out_path):
    """按原始计数池化 per-case 文件。

    不能对 per-case 的百分比取平均：miss 率的分母是"该案例的危险帧数"，
    各案例分母差异很大（highD 三例 0 个危险帧，inD/exiD 有几十个），
    平均会把"没有正例"的案例按 0% 稀释进总体。
    """
    per_case, acc = [], collections.defaultdict(
        lambda: {"phases": collections.Counter(), "n": 0, "tp": 0, "fp": 0, "fn": 0,
                 "tn": 0, "phit": 0.0, "ae": 0.0, "seeds": []})
    by_ds = collections.defaultdict(lambda: collections.defaultdict(
        lambda: {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}))
    if isinstance(paths, str):
        paths = [paths]
    files = []
    for p in paths:
        files.extend(sorted(glob.glob(p)) if any(ch in p for ch in "*?[") else [p])
    for path in files:
        d = json.load(open(path, encoding="utf-8"))
        for c in d.get("per_case") or [d]:
            per_case.append(c)
            ds = c["dataset"]
            for name, v in c["variants"].items():
                if v.get("n", 0) <= 0:
                    continue
                x = acc[name]
                x["n"] += v["n"]
                for k, cnt in v["phases"].items():
                    x["phases"][k] += int(cnt)
                x["tp"] += int(v.get("tp", 0))
                x["fp"] += int(v.get("fp", 0))
                x["fn"] += int(v.get("fn", 0))
                x["tn"] += int(v.get("tn", 0))
                x["phit"] += float(v.get("mean_p_hit0") or 0.0) * v["n"]
                x["ae"] += float(v.get("mean_a_e") or 0.0) * v["n"]
                if v.get("seed_std") is not None:
                    x["seeds"].append(float(v["seed_std"]))
                y = by_ds[ds][name]
                y["n"] += v["n"]
                y["tp"] += int(v.get("tp", 0))
                y["fp"] += int(v.get("fp", 0))
                y["fn"] += int(v.get("fn", 0))
                y["tn"] += int(v.get("tn", 0))

    def _metrics(x):
        tp, fp, fn, tn = x["tp"], x["fp"], x["fn"], x["tn"]
        prec = 100.0 * tp / max(1, tp + fp)
        rec = 100.0 * tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {"miss": (round(100.0 - rec, 2) if (tp + fn) else None),
                "fa": (round(100.0 * fp / max(1, fp + tn), 2) if (fp + tn) else None),
                "recall": round(rec, 2), "precision": round(prec, 2),
                "f1": round(f1, 2), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "positives": tp + fn, "negatives": fp + tn}

    total = {}
    for name, x in acc.items():
        n = x["n"]
        if not n:
            continue
        total[name] = {
            "n": n, "phase_entropy": round(entropy(x["phases"]), 4),
            "n_phases": len([k for k, v in x["phases"].items() if v > 0]),
            "phases": dict(x["phases"]),
            "mean_p_hit0": round(x["phit"] / n, 4),
            "mean_a_e": round(x["ae"] / n, 4),
            "seed_std": (round(float(np.mean(x["seeds"])), 4) if x["seeds"] else None),
            **_metrics(x),
        }
    per_ds = {ds: {name: {"n": y["n"], **_metrics(y)} for name, y in d.items()}
              for ds, d in by_ds.items()}
    doc = {"per_case": per_case, "variants": total, "per_dataset": per_ds,
           "note": ("按原始计数池化；miss=fp 分母为带标签的帧。highD 三例的"
                    "车道感知近碰标签为 0 正例，其 miss 无定义，见 per_dataset。")}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    json.dump(doc, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("%-22s %5s %5s %6s %6s %6s %6s %6s %7s %6s"
          % ("variant", "n", "ph", "ent", "miss", "fa", "rec", "prec", "F1", "p_hit0"))
    for name, v in total.items():
        print("%-22s %5d %5d %6.3f %6s %6s %6.1f %6.1f %7.1f %6.3f"
              % (name, v["n"], v["n_phases"], v["phase_entropy"],
                 "-" if v["miss"] is None else "%6.1f" % v["miss"],
                 "-" if v["fa"] is None else "%6.1f" % v["fa"],
                 v["recall"], v["precision"], v["f1"], v["mean_p_hit0"]))
    print("\nper-dataset (Full / Full-gate):")
    for ds, d in per_ds.items():
        for name in ("Full (ours)", "Full − boundary gate"):
            v = d.get(name)
            if v:
                print("  %-6s %-22s n=%3d pos=%3d miss=%s fa=%s F1=%5.1f"
                      % (ds, name, v["n"], v["positives"],
                         "-" if v["miss"] is None else "%5.1f" % v["miss"],
                         "-" if v["fa"] is None else "%5.1f" % v["fa"], v["f1"]))
    print("→", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
