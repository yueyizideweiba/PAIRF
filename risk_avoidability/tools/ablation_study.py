#!/usr/bin/env python
"""消融实验：逐个关掉本文的四个组件，看相态判别力如何退化。

指标
----
* phase_entropy：相态分布的归一化熵。四级分级若全部塌到一个相态，熵=0；
  均匀分布时=1。这是"分级是否有判别力"的直接度量。
* n_phases：实际出现的相态种数。
* seed_std：同窗口换 5 个随机种子后 p_hit0 的标准差（估计量稳定性）。
* mean_p_hit0 / mean_a_e：风险水平。
"""
from __future__ import annotations

import argparse, dataclasses, json, math, os, sys, collections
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
HORIZON, DT, EPS, RADIUS, MAXP = 3.0, 0.2, 0.05, 60.0, 5

VARIANTS = [
    ("Full (ours)",            dict(pred="qtp", conf=True,  est="analytic", unk="reachability")),
    ("w/o QTP (CV pred.)",     dict(pred="cv",  conf=True,  est="analytic", unk="reachability")),
    ("w/o conformal",          dict(pred="qtp", conf=False, est="analytic", unk="reachability")),
    ("w/o analytic (MC)",      dict(pred="qtp", conf=True,  est="mc",       unk="reachability")),
    ("w/o reachability r_u",   dict(pred="qtp", conf=True,  est="analytic", unk="upper_bound")),
]


def entropy(counts):
    n = sum(counts.values())
    if n == 0:
        return 0.0
    ps = [v / n for v in counts.values() if v > 0]
    if len(ps) <= 1:
        return 0.0
    return float(-sum(p * math.log(p) for p in ps) / math.log(5))   # 5 个相态


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["inD", "rounD", "highD", "exiD"])
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--checkpoint", default="runs/models/qtp.pt")
    ap.add_argument("--conformal-qtp", default="runs/conformal/conformal_qtp.json")
    ap.add_argument("--conformal-cv", default="runs/conformal/conformal_cv.json")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="runs/ablation/ablation.json")
    a = ap.parse_args()

    cfg = C.load_config()
    from experiments.prediction.predictor_qtp import PredictorQTP
    qtp = PredictorQTP(a.checkpoint, horizon_s=HORIZON, dt=DT, max_hist=12)
    cal_q = CF.load(a.conformal_qtp)
    cal_c = CF.load(a.conformal_cv)

    results = {}
    for name, v in VARIANTS:
        phases, phits, aes, stds = collections.Counter(), [], [], []
        for ds in a.datasets:
            dd = REG.resolve_data_dir(ds, cfg)
            rid = 1 if ds == "highD" else 0
            try:
                rec = LA.read_recording(ds, dd, rid)
            except Exception:
                continue
            fps = float(rec.get("fps") or 25.0)
            fut = int(round(HORIZON * fps))
            ego, bn = None, -1
            for tid, tr in rec["tracks"].items():
                if a.start not in tr:
                    continue
                n = sum(1 for f in range(a.start, a.start + a.frames * a.stride) if f in tr)
                if n > bn:
                    ego, bn = int(tid), n
            for f in range(a.start, a.start + a.frames * a.stride, a.stride):
                try:
                    win = LA.build_window(ds, rid, f, ego, history_frames=12,
                                          future_frames=fut, data_dir=dd, config=cfg,
                                          require_future=False)
                except Exception:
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
                pids = [t for _, t in sorted(near)[:MAXP]]
                if not pids:
                    continue
                B = {}
                for p in pids:
                    c2 = dataclasses.replace(ctx, ego_id=int(p))
                    try:
                        b = (qtp.predict(c2) if v["pred"] == "qtp"
                             else predict_baseline(c2, model_type="cv_baseline",
                                                   horizon_s=HORIZON, dt=DT))
                    except Exception:
                        B = {}
                        break
                    if v["conf"]:
                        cal = cal_q if v["pred"] == "qtp" else cal_c
                        b, _ = CF.apply_to_batch(b, cal, group=ds)
                    B[int(p)] = b
                if not B:
                    continue
                try:
                    r = ACS.solve(ctx, B, PARAMS, horizon_s=HORIZON, dt=DT, epsilon=EPS,
                                  samples_per_mode=4, min_samples=1, seed=0,
                                  estimator=v["est"], unknown_policy=v["unk"])
                except Exception:
                    continue
                phases[r.phase] += 1
                phits.append(r.p_hit0)
                aes.append(r.a_e)
                if v["est"] == "mc" and len(stds) < 40:
                    ss = []
                    for sd in range(a.seeds):
                        try:
                            ss.append(ACS.solve(ctx, B, PARAMS, horizon_s=HORIZON, dt=DT,
                                                epsilon=EPS, samples_per_mode=4,
                                                min_samples=1, seed=sd,
                                                estimator="mc",
                                                unknown_policy=v["unk"]).p_hit0)
                        except Exception:
                            pass
                    if len(ss) > 1:
                        stds.append(float(np.std(ss)))
                elif len(stds) < 40:
                    stds.append(0.0)
        results[name] = {
            "phases": dict(phases), "n": sum(phases.values()),
            "phase_entropy": round(entropy(phases), 4),
            "n_phases": len([k for k, v2 in phases.items() if v2 > 0]),
            "mean_p_hit0": round(float(np.mean(phits)), 4) if phits else None,
            "mean_a_e": round(float(np.mean(aes)), 4) if aes else None,
            "seed_std": round(float(np.mean(stds)), 4) if stds else None}
        print("%-24s n=%-4d entropy=%.3f phases=%d p_hit0=%.3f seed_std=%.4f"
              % (name, results[name]["n"], results[name]["phase_entropy"],
                 results[name]["n_phases"], results[name]["mean_p_hit0"] or 0,
                 results[name]["seed_std"] or 0))

    print("\n%-24s %7s %7s %9s %8s %10s  %s"
          % ("变体", "相态熵", "相态数", "p_hit0", "a_e", "种子std", "相态分布"))
    print("-" * 110)
    for name, _ in VARIANTS:
        r = results.get(name)
        if not r:
            continue
        pd = " ".join("%s:%d" % (k[:4], v) for k, v in sorted(r["phases"].items()))
        print("%-24s %7.3f %7d %9.4f %8.4f %10.4f  %s"
              % (name, r["phase_entropy"], r["n_phases"], r["mean_p_hit0"] or 0,
                 r["mean_a_e"] or 0, r["seed_std"] or 0, pd))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    json.dump(results, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n写出", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
