#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Same-QTP 'time-peak' baseline on the 168-window benchmark.

At each time step the 256-draw Sobol marginal contact probability is computed
for the hold action; participants are combined with the same independent union
and the scene score is the maximum over the 3 s horizon.  This mirrors the
'peak' readout in the second-version comparison code, adapted to the v1
QTP (six modes plus p_unknown; two zero-weight slots pad to eight modes).

The path_contact quadrature automatically uses CUDA when torch.cuda is
available and nvcc is on PATH; otherwise it falls back to its float64 NumPy
reference implementation.
"""
from __future__ import annotations
import argparse, copy, dataclasses, glob, json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "highD_inD_exiD_rounD")
os.environ.setdefault("AVF_DATA_HIGHD", os.path.join(DATA, "highD-dataset", "highD-dataset-v1.0", "data"))
os.environ.setdefault("AVF_DATA_IND", os.path.join(DATA, "inD-dataset", "data"))
os.environ.setdefault("AVF_DATA_ROUND", os.path.join(DATA, "rounD-dataset", "data"))
os.environ.setdefault("AVF_DATA_EXID", os.path.join(DATA, "exiD-dataset", "data"))
os.environ.setdefault("RISK_REPO_ROOT", ROOT)
# nvcc is installed under /usr/local/cuda but is not always on PATH in the
# container; path_contact's CUDA branch checks for it explicitly.
os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")


def v2_preds(batch):
    xy = np.asarray([m.xy for m in batch.modes], dtype=float)
    cv = np.asarray([m.meta["cov_profile"]["cov"] for m in batch.modes], dtype=float)
    xy = np.concatenate([xy, xy[:1], xy[:1]], axis=0)
    cv = np.concatenate([cv, cv[:1], cv[:1]], axis=0)
    p = np.asarray([float(m.prob) for m in batch.modes] + [0.0, 0.0, float(batch.p_unknown)])
    return xy, cv, p


def peak_scores(es, targets, preds, n=256):
    from experiments.solver import path_contact
    s, _ = path_contact.inputs(es, targets, preds, steps=75)
    B = len(es)
    # Merge action and time so quadrature evaluates a single step per row,
    # matching the v2 benchmark's 'peak' readout.
    frame = s.transpose(0, 1, 3, 2, 4).reshape(B, 7 * 75, 9, 1, 16)
    q = path_contact.quadrature(frame, np.zeros((1, 2)), n=n)
    q = q[..., 0].reshape(B, 7, 75)
    # Hold action is action 0; union over participants, then peak over time.
    p_time = np.clip(q[:, 0, :], 0.0, 1.0)
    scene_time = 1.0 - np.prod(1.0 - p_time, axis=0)
    return float(scene_time.max()), scene_time


def load_cases():
    out, seen = [], set()
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "benchmark", "cpool", "*.json"))):
        doc = json.load(open(p, encoding="utf-8"))
        for c in doc.get("cases", []):
            k = (c["dataset"], int(c["recording"]), int(c["ego"]), int(c["start"]))
            if k in seen:
                continue
            seen.add(k)
            out.append(c)
    out.sort(key=lambda c: (c["dataset"], int(c["recording"]), int(c["ego"]), int(c["start"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    import avf_config as C
    from experiments import dataset_registry as REG, levelx_adapter as LA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        from experiments.prediction.predictor_qtp_gpu import PredictorQTP as _QTTP
        qtp = _QTTP(os.path.join(ROOT, "runs", "models", "qtp.pt"),
                    horizon_s=3.0, dt=0.2, max_hist=12, device=device)
        print("QTP device", device, flush=True)
    except Exception as exc:  # noqa: BLE001
        print("GPU QTP unavailable, fallback CPU:", repr(exc), flush=True)
        from experiments.prediction.predictor_qtp import PredictorQTP as _QTTP
        qtp = _QTTP(os.path.join(ROOT, "runs", "models", "qtp.pt"),
                    horizon_s=3.0, dt=0.2, max_hist=12)
    from experiments.prediction import conformal as CF

    cal = CF.load(os.path.join(ROOT, "runs", "models", "conformal_qtp.json"))
    cfg = C.load_config()
    cases = load_cases()
    lo = (a.shard * len(cases)) // a.shards
    hi = ((a.shard + 1) * len(cases)) // a.shards
    cases = cases[lo:hi]
    if a.limit:
        cases = cases[:a.limit]
    out = []
    t_all = time.time()
    for ci, case in enumerate(cases):
        ds = case["dataset"]; rid, ego = int(case["recording"]), int(case["ego"])
        ddir = REG.resolve_data_dir(ds, cfg)
        rows = []
        for row in case.get("rows", []):
            f = int(row["frame"])
            try:
                win = LA.build_window(ds, rid, f, ego, history_frames=12, future_frames=75,
                                      data_dir=ddir, config=cfg, require_future=False)
                ctx = win.online_context(); est = ctx.tracks[ego][f]
                near = []
                for tid, tr in ctx.tracks.items():
                    st = tr.get(f)
                    if st is None or int(tid) == ego:
                        continue
                    near.append((math.hypot(st.position[0] - est.position[0],
                                            st.position[1] - est.position[1]), int(tid)))
                pids = [t for dd, t in sorted(near) if dd <= 60.0][:5]
                targets, preds = [], []
                for p in pids:
                    c2 = dataclasses.replace(ctx, ego_id=int(p))
                    batch = qtp.predict(c2)
                    batch, _ = CF.apply_to_batch(copy.deepcopy(batch), cal, group=ds)
                    targets.append(ctx.tracks[p][f]); preds.append(v2_preds(batch))
                if not targets:
                    continue
                score, _ = peak_scores([est] * len(targets), targets, preds)
                rows.append({"frame": f, "s_peak": round(score, 8), "n_part": len(targets)})
            except Exception as exc:  # noqa: BLE001
                print("skip", ds, rid, ego, f, repr(exc), flush=True)
        out.append({"dataset": ds, "recording": rid, "ego": ego, "start": int(case["start"]), "rows": rows})
        if (ci + 1) % 5 == 0:
            print("shard %d/%d case %d/%d elapsed %.1f s" % (a.shard, a.shards, ci + 1, len(cases), time.time() - t_all), flush=True)
    path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"cases": out}, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote", path, "cases", len(out), "rows", sum(len(c["rows"]) for c in out), "elapsed", round(time.time() - t_all, 1))


if __name__ == "__main__":
    main()
