"""Replay selected controls against held-out future positions of the same participants."""
import sys, dataclasses
from pathlib import Path
import numpy as np
import csv
from collections import defaultdict
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import paired_scene_risk as study
from tools import paper_cases as pc
from experiments import levelx_adapter as adapter
from experiments.prediction import conformal
from experiments.solver.action_conditioned_solver import _pose_of
from experiments.solver.primitives import rollout


def overlap(poses, dims, states):
    # Rectangle SAT at equal timestamps, four face normals in the ground plane.
    other = np.array([_pose_of(s) for s in states])
    delta = other[:, [0, 2], 3] - poses[:, [0, 2], 3]
    a = poses[:, [0, 2]][:, :, [0, 2]]
    b = other[:, [0, 2]][:, :, [0, 2]]
    hb = np.array([[s.dimensions[0], s.dimensions[2]] for s in states]) / 2
    ha = np.array([dims[0], dims[2]]) / 2
    gap = np.full(len(poses), -np.inf)
    for axis in (a[:, :, 0], a[:, :, 1], b[:, :, 0], b[:, :, 1]):
        ra = np.abs(np.einsum("ti,tij->tj", axis, a)) @ ha
        rb = (np.abs(np.einsum("ti,tij->tj", axis, b)) * hb).sum(axis=1)
        separation = np.abs((delta * axis).sum(axis=1)) - ra - rb
        gap = np.maximum(gap, separation)
    return bool(np.any(gap <= 0))


def main():
    import torch

    torch.set_num_threads(1)
    groups = defaultdict(list)
    with (study.OUT / "frames.csv").open(encoding="utf-8-sig") as stream:
        for item in csv.DictReader(stream):
            if item["status"] == "ok":
                for key in ("frame", "ego", "recording"):
                    item[key] = int(item[key])
                item["p_keep"] = float(item["p_keep"])
                groups[item["dataset"], item["recording"]].append(
                    SimpleNamespace(**item)
                )
    pred = pc.make_predictor(str(ROOT / "runs/models/qtp.pt"))
    cal = conformal.load(str(ROOT / "runs/models/conformal_qtp.json"))
    rows = []
    for (ds, rid), group in groups.items():
        adapter._REC_CACHE.clear()
        directory = next(
            (ROOT / "highD_inD_exiD_rounD" / (ds + "-dataset")).rglob(
                "data/01_tracks.csv"
            )
        ).parent
        static = None
        for r in group:
            row = dict(
                dataset=ds, recording=rid, ego=r.ego, frame=r.frame, cohort=r.cohort
            )
            rows.append(row)
            w = adapter.build_window(
                ds,
                rid,
                r.frame,
                r.ego,
                history_frames=12,
                future_s=3,
                data_dir=str(directory),
                map_data=static,
                require_future=False,
            )
            if w.map.source in (
                "highd_lanelet2_fit",
                "lanelet2_osm",
                "exid_lanelet2_osm",
            ):
                static = w.map
            ids = [int(float(x)) for x in str(r.participants).split("|")]
            fs = [r.frame + round(i * pc.DT * w.fps) for i in range(1, 16)]
            if any(
                f not in w.future_ground_truth.get(pid, {}) for f in fs for pid in ids
            ):
                row["status"] = "incomplete_future"
                continue
            ctx = w.online_context()
            batches = {
                pid: conformal.apply_to_batch(
                    pred(dataclasses.replace(ctx, ego_id=pid)), cal, group=ds
                )[0]
                for pid in ids
            }
            result = pc.solve_at(ctx, batches)
            assert abs(result.p_hit0 - r.p_keep) < 1e-5
            chosen = result.diagnostics["chosen_action"]["action_id"]
            ego = ctx.tracks[r.ego][r.frame]
            paths = {}
            scores = {}
            costs = {}
            for risk in result.action_risks:
                a = risk.action
                poses = np.array(
                    rollout(
                        _pose_of(ego),
                        (ego.velocity[0], 0.0, ego.velocity[1]),
                        a,
                        pc.HORIZON,
                        pc.DT,
                        pc.PARAMS,
                        dims=ego.dimensions,
                    )["poses"]
                )
                paths[a.action_id] = poses
                scores[a.action_id] = study.field_scores(
                    ctx, batches, poses[:, [0, 2], 3]
                )[1]
                costs[a.action_id] = risk.cost
            field = min(scores, key=lambda k: (scores[k], costs[k], k))
            row.update(status="ok", ours_action=chosen, field_action=field)
            for key, action in [("keep", "u0"), ("field", field), ("ours", chosen)]:
                row[key] = int(
                    any(
                        overlap(
                            paths[action],
                            ego.dimensions,
                            [w.future_ground_truth[pid][f] for f in fs],
                        )
                        for pid in ids
                    )
                )
        print(ds, rid, len(rows), flush=True)
    folder = ROOT / "runs/replay_comparison"
    folder.mkdir(exist_ok=True)
    with (folder / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
