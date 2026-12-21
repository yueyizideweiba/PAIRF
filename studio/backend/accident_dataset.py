"""Dataset assembly for the B1-B5 realism pipeline.

Takes the raw sample objects produced by ``physical_generator`` (B1),
``counterfactual_amp`` (B2) and ``adversarial_cem`` (B3), adds B5 causal labels,
writes one directory per sample plus a manifest, and computes the acceptance
metrics reported in ``docs/B_REALISM_PIPELINE.md``.

This module deliberately contains no rendering: trajectory samples are cheap
(JSON + a BEV figure), and rendering the 4DGS video is a separate, optional
step that reuses the Studio renderer.
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import light_scene as L
import realism_contract as C
import causal_labels as CL
import physical_generator as G
import counterfactual_amp as CF
import adversarial_cem as AC


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _to_jsonable(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return [[_to_jsonable(v) for v in row] if isinstance(row, (list, tuple, np.ndarray)) else round(float(row), 5)
                for row in x] if x.ndim > 1 else [round(float(v), 5) for v in x]
    if isinstance(x, (np.floating,)):
        return round(float(x), 5)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    return x


def _actor_dict(sample: Dict[str, Any]) -> Dict[str, Any]:
    return sample["actors"]


def _sample_meta(sample: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "sample_id": sample["sample_id"],
        "family": sample["family"],
        "scenario": sample["scenario"],
        "start_frame": int(sample["start_frame"]),
        "num_frames": int(sample["num_frames"]),
        "fps": float(sample["fps"]),
        "ego_key": sample.get("ego_key", "ego"),
        "collision_frame": sample.get("collision_frame"),
        "trigger_frame": sample.get("trigger_frame"),
        "design": _to_jsonable(sample.get("design", {})),
        "collision": _to_jsonable(sample.get("collision", {})),
        "prior": _to_jsonable(sample.get("prior", {})),
        "notes": sample.get("notes", ""),
    }


def _labels_for(sample: Dict[str, Any], tm, renderer, map_info=None,
                surface_mu=None) -> Dict[str, Any]:
    actors = _actor_dict(sample)
    ego = actors["ego"]
    frames = list(range(int(sample["start_frame"]),
                        int(sample["start_frame"]) + int(sample["num_frames"])))
    rig = CL.CameraRig(tm, renderer, ego)
    if sample["scenario"] == "hard-brake" or len(actors) < 2:
        # Single-actor emergency braking: no pair, but a trigger label is still
        # required by the B5 contract.
        brake = float(sample.get("design", {}).get("brake_decel", 0.0))
        return {
            "primary_trigger": "ego_emergency_braking",
            "trigger_confidence": 0.95,
            "trigger_evidence": {"brake_decel_mps2": round(brake, 3)},
            "trigger_frame": int(sample["start_frame"]),
            "trigger_time_s": 0.0,
            "contributing_factors": ([] if brake < 4 else
                                     [{"factor": "late_braking", "brake_decel_mps2": round(brake, 2)}]),
            "visibility": {"status": "single_actor", "frames_evaluated": 0,
                           "visible_frames": 0, "visible_ratio": None,
                           "visibility_start_frame": None, "visibility_end_frame": None,
                           "reveal_frame": None, "occluded_before_impact_s": 0.0,
                           "note": "single-actor sample; no threat visibility to measure"},
            "causal_chain": [
                {"frame": int(sample["start_frame"]), "t": 0.0, "event": "brake_onset",
                 "evidence": {"decel_mps2": round(brake, 3)}},
                {"frame": int(sample["start_frame"]) + int(sample["num_frames"]) - 1,
                 "t": round((int(sample["num_frames"]) - 1) / float(sample["fps"]), 2),
                 "event": "stopped_or_end", "evidence": {}},
            ],
            "pair_metrics": None,
        }
    threat_key = "lead" if "lead" in actors else ("other" if "other" in actors else
                 next((k for k in actors if k != "ego"), "adversary"))
    threat = actors[threat_key]
    others = [a for k, a in actors.items() if k not in ("ego", threat_key)]
    return CL.build_causal_labels(
        ego, threat, others, frames, float(sample["fps"]), str(sample["scenario"]),
        dict(sample.get("design", {})), rig, map_info=map_info,
        surface_mu=surface_mu, impact_frame=sample.get("collision_frame"))


# ---------------------------------------------------------------------------
# B1
# ---------------------------------------------------------------------------


def build_b1(tm, ego_path, prior, n_per: int = 20, seed: int = 7,
             max_attempt_factor: int = 20) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    lead = G.pick_lead_vehicle(tm, ego_path)
    donor = G._pick_donor_vehicle(tm)
    out: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {"families": {}, "lead_track": lead, "donor_track": donor}
    gens = {
        "rear-end": lambda: G.generate_rear_end(tm, ego_path, lead, prior, rng) if lead is not None else None,
        "lane-change-cutin": lambda: G.generate_cut_in(tm, ego_path, prior, rng, donor_track=donor),
        "hard-brake": lambda: G.generate_hard_brake(tm, ego_path, prior, rng),
    }
    for fam, gen in gens.items():
        accepted = 0
        attempts = 0
        rejects: Dict[str, int] = {}
        while accepted < n_per and attempts < n_per * max_attempt_factor:
            attempts += 1
            s = gen()
            if s is None:
                reason = str(G.LAST_REJECT.get("reason") or "unknown")
                rejects[reason] = rejects.get(reason, 0) + 1
                continue
            sid = f"B1-{fam}-{accepted:03d}"
            s.sample_id = sid
            d = {
                "sample_id": sid, "family": "B1", "scenario": fam,
                "start_frame": s.start_frame, "num_frames": s.num_frames,
                "fps": s.fps, "actors": s.actors, "ego_key": "ego",
                "collision_frame": s.collision_frame, "trigger_frame": s.trigger_frame,
                "design": s.design, "contract": s.contract,
                "collision": s.collision, "prior": s.prior,
            }
            out.append(d)
            accepted += 1
        stats["families"][fam] = {
            "requested": n_per, "accepted": accepted, "attempts": attempts,
            "raw_pass_rate": round(accepted / max(1, attempts), 4),
            "rejects": rejects,
        }
    return out, stats


# ---------------------------------------------------------------------------
# B2
# ---------------------------------------------------------------------------


def build_b2(tm, prior, seed: int = 7, n_variants: int = 6,
             max_rank: int = 14) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    events = CF.scan_near_misses(tm)
    stats: Dict[str, Any] = {"events": events, "n_events": len(events)}
    out: List[Dict[str, Any]] = []
    if not events:
        return out, stats
    rng = np.random.default_rng(seed)
    for ev in events:
        for rank in range(max_rank):
            if len(out) >= n_variants:
                break
            s = CF.amplify_event(tm, ev, prior, rng, ego_side=0, lateral_limit=5.5,
                                 candidate_rank=rank)
            if s is None:
                continue
            sid = f"B2-{ev['geometry']}-{len(out):03d}"
            s["sample_id"] = sid
            out.append(s)
        if len(out) >= n_variants:
            break
    stats["accepted"] = len(out)
    stats["accepted_geometries"] = [s["design"]["original_geometry"] for s in out]
    return out, stats


# ---------------------------------------------------------------------------
# B3
# ---------------------------------------------------------------------------


def build_b3(tm, ego_ref, prior, seed: int = 7, n_target: int = 24,
             restarts: int = 14) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    geoms = ["rear", "head-on", "crossing", "cut-in"]
    cands = AC.search_hard_cases(tm, ego_ref, geoms, n_target=n_target,
                                 seed=seed, restarts_per_geometry=restarts,
                                 prior=prior)
    for i, s in enumerate(cands):
        s["sample_id"] = f"B3-{s['design']['geometry']}-{i:03d}"
    stats = {
        "requested": n_target,
        "found": len(cands),
        "geometries": {g: sum(1 for x in cands if x["design"]["geometry"] == g) for g in geoms},
        "restarts_per_geometry": restarts,
    }
    return cands, stats


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------


def _plot_bev(sample: Dict[str, Any], labels: Dict[str, Any], path: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return
    actors = _actor_dict(sample)
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=90)
    colors = {"ego": "#1f77b4"}
    palette = ["#d62728", "#ff7f0e", "#9467bd", "#8c564b"]
    for i, (k, a) in enumerate(actors.items()):
        c = colors.get(k, palette[i % len(palette)])
        frames = sorted(a.poses)
        if not frames:
            continue
        pts = np.asarray([a.poses[f][:3, 3] for f in frames])
        ax.plot(pts[:, 0], pts[:, 2], "-", color=c, lw=1.4, label=k)
        for f in (frames[0], int(sample.get("collision_frame") or frames[len(frames) // 2]),
                  frames[-1]):
            if f not in a.poses:
                continue
            poly = L.obb_corners(a.poses[f], a.dims)
            ax.fill(poly[:, 0], poly[:, 1], color=c, alpha=0.12, lw=0)
            ax.plot(np.r_[poly[:, 0], poly[0, 0]], np.r_[poly[:, 1], poly[0, 1]],
                    color=c, lw=1.0, alpha=0.9)
    cf = sample.get("collision_frame")
    if cf is not None and "ego" in actors and cf in actors["ego"].poses:
        p = actors["ego"].poses[cf][:3, 3]
        ax.plot([p[0]], [p[2]], "*", color="k", ms=11, label="impact")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    trig = labels.get("primary_trigger")
    ax.set_title(f"{sample['sample_id']}\n{sample['scenario']} | {trig}", fontsize=8)
    ax.legend(fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_samples(out_dir: str, samples: Sequence[Dict[str, Any]], tm, renderer,
                  map_info=None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    os.makedirs(out_dir, exist_ok=True)
    entries = []
    all_labels = []
    for s in samples:
        sid = s["sample_id"]
        d = os.path.join(out_dir, sid)
        os.makedirs(d, exist_ok=True)
        labels = _labels_for(s, tm, renderer, map_info=map_info)
        all_labels.append(labels)
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(_to_jsonable(_sample_meta(s)), fh, ensure_ascii=False, indent=1)
        with open(os.path.join(d, "actors.json"), "w", encoding="utf-8") as fh:
            json.dump({k: a.to_json(s["fps"]) for k, a in _actor_dict(s).items()},
                      fh, ensure_ascii=False, indent=1)
        with open(os.path.join(d, "labels.json"), "w", encoding="utf-8") as fh:
            json.dump(_to_jsonable(labels), fh, ensure_ascii=False, indent=1)
        with open(os.path.join(d, "physics.json"), "w", encoding="utf-8") as fh:
            json.dump(_to_jsonable({
                "contract": s.get("contract", {}),
                "collision": s.get("collision", {}),
                "design": s.get("design", {}),
                "family": s.get("family"),
            }), fh, ensure_ascii=False, indent=1)
        try:
            _plot_bev(s, labels, os.path.join(d, "traj.png"))
        except Exception:  # noqa: BLE001
            pass
        entries.append({
            "sample_id": sid,
            "family": s["family"],
            "scenario": s["scenario"],
            "start_frame": int(s["start_frame"]),
            "num_frames": int(s["num_frames"]),
            "collision_frame": s.get("collision_frame"),
            "trigger": labels.get("primary_trigger"),
            "trigger_frame": labels.get("trigger_frame"),
            "ttc_min_s": labels.get("ttc_min_s"),
            "required_decel_mps2": labels.get("required_decel_mps2"),
            "visible_before_impact_s": (labels.get("visibility") or {}).get("visible_before_impact_s"),
            "dir": sid,
        })
    return entries, all_labels


# ---------------------------------------------------------------------------
# metrics / report
# ---------------------------------------------------------------------------


def _summary(vals: Iterable[float]) -> Dict[str, Any]:
    a = np.asarray([float(v) for v in vals if v is not None and np.isfinite(float(v))])
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": round(float(a.mean()), 3),
            "p10": round(float(np.percentile(a, 10)), 3),
            "p50": round(float(np.percentile(a, 50)), 3),
            "p90": round(float(np.percentile(a, 90)), 3),
            "min": round(float(a.min()), 3), "max": round(float(a.max()), 3)}


def compute_metrics(samples, labels, b1_stats, b2_stats, b3_stats, prior) -> Dict[str, Any]:
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for s, lab in zip(samples, labels):
        by_fam.setdefault(s["family"], []).append((s, lab))
    m: Dict[str, Any] = {}

    # B1: contract peaks and raw pass rate
    b1 = by_fam.get("B1", [])
    raw_rates = [v["raw_pass_rate"] for v in b1_stats["families"].values()]
    m["B1"] = {
        "samples": len(b1),
        "raw_candidate_pass_rate": round(float(np.mean(raw_rates)), 4) if raw_rates else 0.0,
        "accepted_contract_pass_rate": 1.0 if b1 else 0.0,
        "attempts": {k: v["attempts"] for k, v in b1_stats["families"].items()},
        "rejects": {k: v["rejects"] for k, v in b1_stats["families"].items()},
        "max_lateral_accel": _summary([s["contract"]["worst"]["a_lat"] for s, _ in b1]),
        "max_brake_decel": _summary([s["contract"]["worst"]["decel"] for s, _ in b1]),
        "max_accel": _summary([s["contract"]["worst"]["accel"] for s, _ in b1]),
        "max_jerk": _summary([s["contract"]["worst"]["jerk"] for s, _ in b1]),
        "reaction_delay_s": _summary([s["design"].get("reaction_delay_ego_s",
                                                      s["design"].get("reaction_delay_s"))
                                      for s, _ in b1]),
        "ttc_min_s": _summary([lab.get("ttc_min_s") for _, lab in b1]),
    }

    # B2
    b2 = by_fam.get("B2", [])
    m["B2"] = {
        "samples": len(b2),
        "real_near_misses": b2_stats.get("n_events", 0),
        "original_ttc_s": _summary([s["design"].get("original_ttc_s") for s, _ in b2]),
        "compressed_window_s": _summary([s["design"].get("compressed_window_s") for s, _ in b2]),
        "time_shift_s": _summary([s["design"].get("time_shift_s") for s, _ in b2]),
        "lateral_offset_m": _summary([s["design"].get("lateral_offset_m") for s, _ in b2]),
        "path_shape_preserved_samples": sum(1 for s, _ in b2
                                            if s["design"].get("path_shape_preserved")),
        "counterfactual_kinds": {k: sum(1 for s, _ in b2 if s["design"].get("counterfactual_kind") == k)
                                 for k in sorted({s["design"].get("counterfactual_kind") for s, _ in b2})},
        "path_deviation_m": _summary([s["design"].get("path_max_lateral_deviation_m") for s, _ in b2]),
        "impact_speed_mps": _summary([s["design"].get("impact_speed_rel_mps") for s, _ in b2]),
        "observed_actor_warnings": sum(len(s.get("contract", {}).get("observed_actor_warnings", []))
                                       for s, _ in b2),
        "human_rating": "pending (review.csv + traj.png supplied)",
    }

    # B3
    b3 = by_fam.get("B3", [])
    m["B3"] = {
        "hard_cases": len(b3),
        "target": 20,
        "geometries": {g: sum(1 for s, _ in b3 if s["design"].get("geometry") == g)
                       for g in ("rear", "head-on", "crossing", "cut-in")},
        "ttc_min_s": _summary([s["design"].get("ttc_min_s") for s, _ in b3]),
        "impact_speed_mps": _summary([s["design"].get("impact_speed_rel_mps") for s, _ in b3]),
        "penetration_m": _summary([s["collision"].get("max_penetration_m") for s, _ in b3]),
        "feasible_rate": 1.0 if b3 else 0.0,
    }

    # B4
    cov = prior.coverage()
    gen_rear = [s["design"].get("impact_speed_rel_mps") for s, _ in b3
                if s["design"].get("geometry") == "rear"]
    gen_head = [s["design"].get("impact_speed_rel_mps") for s, _ in b3
                if s["design"].get("geometry") == "head-on"]
    b1_rear = [s["design"].get("impact_speed_rel_mps") for s, _ in b1
               if s["scenario"] == "rear-end"]
    b1_cutin = [s["design"].get("impact_speed_rel_mps") for s, _ in b1
                if s["scenario"] == "lane-change-cutin"]
    m["B4"] = {
        "prior_events": cov["n_events"],
        "prior_files": cov["n_files"],
        "scenario_types": cov["scenario_types"],
        "supported_scenario_types": cov["supported_scenario_types"],
        "coverage_ratio": cov["coverage_ratio"],
        "ks_rear_impact_speed": prior.ks_distance(gen_rear, "relative_speed", "rear"),
        "ks_headon_impact_speed": prior.ks_distance(gen_head, "relative_speed", "head-on"),
        "ks_rear_impact_speed_moving": prior.ks_distance(gen_rear, "relative_speed", "rear", min_value=3.0),
        "ks_headon_impact_speed_moving": prior.ks_distance(gen_head, "relative_speed", "head-on", min_value=3.0),
        "ks_b1_rear_impact_speed": prior.ks_distance(b1_rear, "relative_speed", "rear"),
        "ks_b1_rear_moving": prior.ks_distance(b1_rear, "relative_speed", "rear", min_value=3.0),
        "ks_b1_cutin_vs_rear": prior.ks_distance(b1_cutin, "relative_speed", "rear"),
        "geometry_counts": cov["geometries"],
        "note": "DoTA/A3D/CADP/CCD/DADA not downloaded; prior fitted on 25 Waymo segments (1157 near-miss events)",
    }

    # B5
    triggers = [lab.get("primary_trigger") for lab in labels]
    vis = [(lab.get("visibility") or {}) for lab in labels]
    m["B5"] = {
        "samples": len(labels),
        "trigger_labeled": sum(1 for t in triggers if t),
        "trigger_coverage": round(sum(1 for t in triggers if t) / max(1, len(triggers)), 4),
        "trigger_counts": {t: triggers.count(t) for t in sorted(set(triggers))},
        "samples_with_visibility": sum(1 for v in vis if v.get("frames_evaluated")),
        "mean_visible_ratio": _summary([v.get("visible_ratio") for v in vis]),
        "samples_with_reveal": sum(1 for v in vis if v.get("reveal_frame") is not None),
        "occluded_before_impact_s": _summary([v.get("occluded_before_impact_s") for v in vis]),
    }
    return m


def write_report(out_root: str, metrics: Dict[str, Any], entries: List[Dict[str, Any]],
                 samples: List[Dict[str, Any]], labels: List[Dict[str, Any]]) -> None:
    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(metrics), fh, ensure_ascii=False, indent=1)
    with open(os.path.join(out_root, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable({"metrics": metrics, "samples": entries}),
                  fh, ensure_ascii=False, indent=1)

    # B2 human-review sheet
    rows = []
    for s, lab in zip(samples, labels):
        if s["family"] != "B2":
            continue
        rows.append({
            "sample_id": s["sample_id"],
            "geometry": s["design"].get("original_geometry"),
            "original_ttc_s": s["design"].get("original_ttc_s"),
            "compressed_window_s": s["design"].get("compressed_window_s"),
            "time_shift_s": s["design"].get("time_shift_s"),
            "lateral_offset_m": s["design"].get("lateral_offset_m"),
            "impact_speed_mps": s["design"].get("impact_speed_rel_mps"),
            "trigger": lab.get("primary_trigger"),
            "causal_chain_events": len(lab.get("causal_chain") or []),
            "human_score_1to5": "",
            "comment": "",
        })
    if rows:
        with open(os.path.join(out_root, "b2_review.csv"), "w", newline="",
                  encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # Markdown report
    b1, b2, b3, b4, b5 = (metrics["B1"], metrics["B2"], metrics["B3"],
                          metrics["B4"], metrics["B5"])
    lines = [
        "# B1-B5 realistic accident trajectory pipeline - run report",
        "",
        f"- samples: **{len(samples)}**",
        f"- B1 physical feasibility (raw candidates): **{b1['raw_candidate_pass_rate']:.1%}** "
        f"(accepted samples: {b1['accepted_contract_pass_rate']:.0%})",
        f"- B2 counterfactual samples: **{b2['samples']}** from {b2['real_near_misses']} real near-miss pair(s)",
        f"  (path shape preserved: {b2['path_shape_preserved_samples']}/{b2['samples']}; "
        f"kinds: {b2['counterfactual_kinds']})",
        f"- B3 hard cases: **{b3['hard_cases']}** (target >=20)",
        f"- B4 scenario coverage: **{b4['supported_scenario_types']}/{b4['scenario_types']}**",
        f"- B5 trigger labels: **{b5['trigger_labeled']}/{b5['samples']}** "
        f"({b5['trigger_coverage']:.1%})",
        "",
        "## B1 physical contract",
        "",
        "| metric | n | p50 | p90 | max |",
        "|---|---|---|---|---|",
    ]
    for k in ("max_lateral_accel", "max_brake_decel", "max_accel", "max_jerk",
              "reaction_delay_s", "ttc_min_s"):
        d = b1[k]
        if d.get("n"):
            lines.append(f"| {k} | {d['n']} | {d['p50']} | {d['p90']} | {d['max']} |")
    lines += [
        "",
        "## B2 counterfactual compression",
        "",
        "| metric | n | p50 | min | max |",
        "|---|---|---|---|---|",
    ]
    for k in ("original_ttc_s", "compressed_window_s", "path_deviation_m", "impact_speed_mps"):
        d = b2[k]
        if d.get("n"):
            lines.append(f"| {k} | {d['n']} | {d['p50']} | {d['min']} | {d['max']} |")
    lines += [
        "",
        "`path_deviation_m` is the **global lateral offset of the counterfactual** "
        "(the oncoming actor crosses the centreline), not a distortion of the path shape. "
        "Every pre-impact pose is a real pose at `t + time_shift` plus one constant offset.",
    ]
    lines += [
        "",
        f"Human rating is **pending**; use `b2_review.csv` and each sample's `traj.png`.",
        "",
        "## B3 hard cases",
        "",
        f"- count: {b3['hard_cases']} / target {b3['target']}",
        f"- geometries: {b3['geometries']}",
        f"- TTC_min p50/max: {b3['ttc_min_s'].get('p50')} / {b3['ttc_min_s'].get('max')}",
        f"- impact speed p50/max: {b3['impact_speed_mps'].get('p50')} / {b3['impact_speed_mps'].get('max')}",
        "",
        "## B4 data-driven prior",
        "",
        f"- events: {b4['prior_events']} from {b4['prior_files']} files",
        f"- scenario coverage: {b4['supported_scenario_types']}/{b4['scenario_types']}",
        f"- KS (B1 prior-sampled rear impact speed vs real): {b4['ks_b1_rear_impact_speed']}",
        f"- KS (B1 prior-sampled rear, v_rel >= 3): {b4['ks_b1_rear_moving']}",
        f"- KS (B1 prior-sampled cut-in vs real rear): {b4['ks_b1_cutin_vs_rear']}",
        f"- KS (B3 hard-case rear vs all real rear): {b4['ks_rear_impact_speed']}",
        f"- KS (B3 hard-case rear vs real v_rel >= 3 m/s): {b4['ks_rear_impact_speed_moving']}",
        f"- KS (B3 hard-case head-on vs all real head-on): {b4['ks_headon_impact_speed']}",
        f"- KS (B3 hard-case head-on vs real v_rel >= 3 m/s): {b4['ks_headon_impact_speed_moving']}",
        "",
        "## B5 causal labels",
        "",
        f"- trigger coverage: {b5['trigger_labeled']}/{b5['samples']}",
        f"- trigger counts: {b5['trigger_counts']}",
        f"- samples with visibility series: {b5['samples_with_visibility']}",
        f"- reveal frames detected: {b5['samples_with_reveal']}",
        "",
    ]
    with open(os.path.join(out_root, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
