"""Paired field / keep-action / action-library experiment on the four LevelX datasets."""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import levelx_adapter as adapter
from experiments.prediction import conformal
from experiments.solver.action_conditioned_solver import _pose_of
from experiments.solver.primitives import rollout
from tools import paper_cases as pc

DATASETS = ("inD", "rounD", "highD", "exiD")
SEED = 307233
OUT = ROOT / "runs" / "paired_scene_risk"


def study_windows(dataset, directory):
    spec = json.loads((ROOT / "runs/paper" / f"cases_{dataset}.json").read_text("utf-8"))
    windows = [(c["recording"], c["ego"], c["start"], c["frames"], "paper")
               for c in spec["picked"]]
    papers = {w[0] for w in windows}
    recordings = sorted(int(p.name.split("_")[0]) for p in directory.glob("*_tracksMeta.csv"))
    rng = random.Random(SEED + DATASETS.index(dataset))
    # Sample four other recordings and one passenger car per recording, before computing risk.
    for rid in rng.sample([r for r in recordings if r not in papers], 4):
        with (directory / f"{rid:02d}_tracksMeta.csv").open(newline="") as f:
            candidates = sorted((int(r.get("trackId", r.get("id"))),
                                 int(r["initialFrame"]), int(r["finalFrame"]))
                                for r in csv.DictReader(f) if r["class"].lower() == "car"
                                and int(r["numFrames"]) >= 265)
        ego, first, last = rng.choice(candidates)
        start = rng.randint(first + 11, last - 249)
        windows.append((rid, ego, start, 250, "unselected"))
    return windows


def field_scores(ctx, batches, keep_xy):
    """Sum modal elliptical kernels at each common time, then take the horizon maximum.

    Each kernel has unit peak. Its covariance is the calibrated position covariance
    plus a rotated footprint with semi-length / semi-width as spatial scales.
    """
    frame = ctx.frame
    ego_xy = ctx.tracks[ctx.ego_id][frame].position
    probes = np.stack((np.broadcast_to(ego_xy, keep_xy.shape), keep_xy))
    series = np.zeros(probes.shape[:2])
    for pid, batch in batches.items():
        st = ctx.tracks[pid][frame]
        width, _, length = st.dimensions
        for mode in batch.modes:
            xy = np.asarray(mode.xy)
            velocity = np.diff(xy, axis=0, prepend=[st.position])
            theta = math.pi / 2 - st.yaw
            headings = []
            for dx, dz in velocity:
                if math.hypot(dx, dz) > 1e-3:
                    theta = math.atan2(dz, dx)
                headings.append(theta)
            c, s = np.cos(headings), np.sin(headings)
            cov = np.asarray(mode.meta["cov_profile"]["cov"])
            long, lat = (length / 2) ** 2, (width / 2) ** 2
            xx = cov[:, 0] + long*c*c + lat*s*s
            xz = cov[:, 1] + (long-lat)*c*s
            zz = cov[:, 2] + long*s*s + lat*c*c
            det = xx*zz - xz*xz
            if np.any(det <= 0):
                raise ValueError("Nonpositive field covariance")
            dx, dz = (probes - xy).transpose(2, 0, 1)
            quadratic = (zz*dx**2 - 2*xz*dx*dz + xx*dz**2) / det
            series += mode.prob * np.exp(-0.5 * quadratic)
    return series.max(axis=1)


def tier(p0, pc_min, pe_min, budget):
    if p0 <= budget + 1e-12:
        return "keep"
    if pc_min <= budget + 1e-12:
        return "comfort"
    if pe_min <= budget + 1e-12:
        return "emergency_only"
    return "none"


def evaluate(ctx, predict, calibration):
    ego = ctx.tracks[ctx.ego_id][ctx.frame]
    neighbors = []
    for pid, track in ctx.tracks.items():
        if pid != ctx.ego_id and ctx.frame in track:
            distance = math.dist(ego.position, track[ctx.frame].position)
            if distance <= pc.NEAR_RADIUS:
                neighbors.append((distance, pid))
    batches = {}
    for _, pid in sorted(neighbors)[:pc.MAX_PARTICIPANTS]:
        raw = predict(dataclasses.replace(ctx, ego_id=pid))
        batches[pid], _ = conformal.apply_to_batch(raw, calibration, group=ctx.dataset)
    if not batches:
        return {"status": "no_participant"}
    result = pc.solve_at(ctx, batches)
    actions = result.action_risks
    u0 = next(r for r in actions if r.action.action_id == "u0")
    path = rollout(_pose_of(ego), (ego.velocity[0], 0., ego.velocity[1]), u0.action,
                   pc.HORIZON, pc.DT, pc.PARAMS, dims=ego.dimensions)
    keep_xy = np.asarray(path["poses"])[:, [0, 2], 3]
    field, along = field_scores(ctx, batches, keep_xy)
    # Diagnostics serialize the budget at six decimals. Recover its full precision.
    eps = max(pc.EPS, u0.unknown_mass) if u0.unknown_mass <= 0.5 else pc.EPS
    assert abs(eps - result.diagnostics["epsilon_effective"]) < 5.1e-7
    p0, mc, me = result.p_hit0, result.p_hit_min_uc, result.p_hit_min_ue
    assert 0 <= me <= mc + 1e-10 and 0 <= mc <= 1 and 0 <= p0 <= 1
    assert np.isfinite([field, along]).all()
    counts = [sum(r.p_hit <= eps + 1e-12 for r in actions if r.action.set_name == name)
              for name in ("uc", "ue")]
    return dict(status="impact" if result.diagnostics["impact_pairs"] else "ok",
                participants="|".join(map(str, batches)), field_static=field, field_keep=along,
                p_keep=p0, p_keep_known=u0.known_hit, min_comfort=mc, min_emergency=me,
                budget=eps, n_comfort=counts[0], n_emergency_inclusive=counts[1],
                best_comfort=result.best_uc.action.action_id if result.best_uc else "",
                best_emergency=result.best_ue.action.action_id if result.best_ue else "",
                tier=tier(p0, mc, me, eps), tier_fixed_005=tier(p0, mc, me, pc.EPS))


def run(dataset, stride, out):
    import torch
    torch.set_num_threads(1)
    directory, = (ROOT / "highD_inD_exiD_rounD" / (dataset + "-dataset")).rglob("data/01_tracks.csv")
    directory = directory.parent
    windows = study_windows(dataset, directory)
    predict = pc.make_predictor(str(ROOT / "runs/models/qtp.pt"))
    calibration = conformal.load(str(ROOT / "runs/models/conformal_qtp.json"))
    records = defaultdict(list)
    for rid, ego, start, length, cohort in windows:
        records[rid].append((ego, start, length, cohort))
    rows = []
    for rid, cases in records.items():
        adapter._REC_CACHE.clear()  # Each recording is used by this block only.
        static_map = None
        for ego, start, length, cohort in cases:
            for offset in range(0, length, stride):
                window = adapter.build_window(dataset, rid, start + offset, ego, history_frames=12,
                                              future_s=pc.HORIZON, data_dir=str(directory),
                                              map_data=static_map, require_future=False)
                if window.map.source in ("highd_lanelet2_fit", "lanelet2_osm", "exid_lanelet2_osm"):
                    static_map = window.map
                row = dict(dataset=dataset, recording=rid, ego=ego, start=start, frame=start+offset,
                           t_s=offset/window.fps, cohort=cohort)
                row.update(evaluate(window.online_context(), predict, calibration))
                rows.append(row)
            print(dataset, cohort, rid, ego, len(rows), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{dataset}.csv"
    temporary = path.with_suffix(".tmp")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with temporary.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be positive")
    for ds in args.datasets:
        run(ds, args.stride, args.out)
