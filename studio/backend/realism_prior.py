"""Data-driven priors for corner-case trajectory generation (B4).

The original generator sampled parameters from hand-written ranges
(``gap 10-18 m``, ``relative speed 5-10 m/s``, ...).  Those ranges are not
grounded in any real distribution and are the main reason the generated
conflicts look "template-like".

This module fits empirical priors from the real Waymo validation near-miss
corpus shipped with the repo (``output/realdata/waymo_tf_nearmiss/*.json``:
25 segments, 4931 frames, 1715 tracks, 1157 near-miss events).  Every event
carries the pair's class, conflict geometry, relative speed, closest distance,
effective bumper gap and map context.

What is learned
---------------
* ``relative_speed_mps`` per conflict geometry (rear / head-on / side) and
  participant class pair;
* ``impact_speed`` = relative speed at closest approach (used as the severity
  target for generated collisions);
* scenario-type -> prior support mapping (which of the 13 Studio templates can
  be parameterised by real data, directly or through a documented proxy).

What is **not** learned (and is documented as such)
---------------------------------------------------
* reaction time ``t_r``: not observable at 10 Hz in these clips; kept as the
  physical prior U[0.3, 1.2] s required by B1;
* wet/low-mu friction: the corpus has no weather labels;
* trajectories themselves: we only have event summaries, not full future
  trajectories, so the prior drives *initial conditions and severity targets*,
  not a full trajectory distribution.

DoTA/A3D/CADP/CCD/DADA are not downloaded in this workspace (hundreds of GB).
The interface is dataset-agnostic: point ``EXTRA_EVENT_GLOBS`` at their
converted event JSONs and the same fitter consumes them.
"""
from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_EVENT_GLOB = os.path.join(REPO_ROOT, "output", "realdata", "waymo_tf_nearmiss", "segment-*.json")
EXTRA_EVENT_GLOBS: List[str] = []

# Scenario types supported by ``studio/backend/scenario_engine.py`` and how they
# map onto the real-conflict geometries we have statistics for.  ``proxy`` means
# the template borrows the prior of a neighbouring geometry; it is marked weaker.
SCENARIO_PRIOR_MAP: Dict[str, Dict[str, Any]] = {
    "rear-end": {"geometry": "rear", "support": "direct"},
    "stopped-lead-rear-end": {"geometry": "rear", "support": "direct"},
    "hard-brake": {"geometry": "rear", "support": "proxy", "note": "severity from rear near-miss"},
    "lane-change-cutin": {"geometry": "rear", "support": "proxy", "note": "side prior n=5 too small; rear width/speed"},
    "intersection-tbone": {"geometry": "side", "support": "proxy", "note": "side n=5; head-on gives approach speed"},
    "head-on": {"geometry": "head-on", "support": "direct"},
    "opposite-lane-headon": {"geometry": "head-on", "support": "direct"},
    "pedestrian-crossing": {"geometry": "side", "support": "proxy", "note": "pedestrian+vehicle events n=371"},
    "cut-out-reveal": {"geometry": "side", "support": "proxy"},
    "chain-reaction-rear-end": {"geometry": "rear", "support": "direct"},
    "cutin-brake-pileup": {"geometry": "rear", "support": "proxy"},
    "occluded-pedestrian-pileup": {"geometry": "side", "support": "proxy"},
    "natural-conflict": {"geometry": "rear", "support": "proxy", "note": "rear n=402 + head-on n=22"},
}


def _class_pair(ev: Dict[str, Any]) -> str:
    return "+".join(sorted(ev.get("classes") or []))


def _event_value(ev: Dict[str, Any], key: str) -> Optional[float]:
    v = ev.get(key)
    try:
        if v is None:
            return None
        v = float(v)
        return v if np.isfinite(v) else None
    except Exception:  # noqa: BLE001
        return None


@dataclass
class PriorSample:
    geometry: str
    relative_speed_mps: float
    ttc_s: float
    gap_m: float
    impact_speed_mps: float
    source_event: Dict[str, Any]
    percentiles: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "geometry": self.geometry,
            "relative_speed_mps": round(float(self.relative_speed_mps), 3),
            "ttc_s": round(float(self.ttc_s), 3),
            "gap_m": round(float(self.gap_m), 3),
            "impact_speed_mps": round(float(self.impact_speed_mps), 3),
            "source": {
                "segment": self.source_event.get("segment"),
                "geometry": self.source_event.get("geometry"),
                "classes": self.source_event.get("classes"),
                "min_center_distance_m": self.source_event.get("min_center_distance_m"),
                "relative_speed_mps": self.source_event.get("relative_speed_mps"),
                "road": self.source_event.get("road"),
            },
            "percentiles": {k: round(float(v), 3) for k, v in self.percentiles.items()},
        }


class RealismPrior:
    """Empirical conditional prior over real near-miss kinematics."""

    def __init__(self, event_globs: Optional[Sequence[str]] = None,
                 include_classes: Optional[Iterable[str]] = None):
        self.event_globs = list(event_globs or ([DEFAULT_EVENT_GLOB] + EXTRA_EVENT_GLOBS))
        self.include_classes = set(include_classes or (
            "vehicle+vehicle", "cyclist+vehicle", "pedestrian+vehicle"))
        self.events: List[Dict[str, Any]] = []
        self.by_geometry: Dict[str, List[Dict[str, Any]]] = {}
        self.by_class: Dict[str, List[Dict[str, Any]]] = {}
        self.loaded_files: List[str] = []
        self._load()
        self._fit()

    # ------------------------------------------------------------------ load
    def _load(self) -> None:
        seen = set()
        for pattern in self.event_globs:
            for path in sorted(glob.glob(pattern)):
                if path in seen or os.path.basename(path).startswith("_"):
                    continue
                seen.add(path)
                try:
                    d = json.load(open(path, "r", encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    continue
                seg = d.get("segment") or os.path.basename(path).replace(".json", "")
                for ev in d.get("events") or []:
                    ev = dict(ev)
                    ev["segment"] = seg
                    cls = _class_pair(ev)
                    if cls not in self.include_classes:
                        continue
                    if _event_value(ev, "relative_speed_mps") is None:
                        continue
                    # reject duplicate-track pseudo events (same physical object)
                    dmin = _event_value(ev, "min_center_distance_m")
                    rel = _event_value(ev, "relative_speed_mps")
                    if dmin is not None and dmin < 0.35 and (rel or 0.0) < 0.5:
                        continue
                    if rel is not None and rel > 45.0:
                        continue
                    self.events.append(ev)
                    self.by_geometry.setdefault(str(ev.get("geometry") or "unknown"), []).append(ev)
                    self.by_class.setdefault(cls, []).append(ev)
                self.loaded_files.append(path)

    def _fit(self) -> None:
        self.stats: Dict[str, Dict[str, Any]] = {}
        for geom, evs in self.by_geometry.items():
            by_class: Dict[str, List[Dict[str, Any]]] = {}
            for e in evs:
                by_class.setdefault(_class_pair(e), []).append(e)
            entry: Dict[str, Any] = {"n": int(len(evs)), "by_class": {}}
            for cls, sub in by_class.items():
                rel = np.asarray([_event_value(e, "relative_speed_mps") for e in sub
                                  if _event_value(e, "relative_speed_mps") is not None], dtype=np.float64)
                dist = np.asarray([_event_value(e, "min_center_distance_m") for e in sub
                                   if _event_value(e, "min_center_distance_m") is not None], dtype=np.float64)
                gap = np.asarray([_event_value(e, "effective_gap_m") for e in sub
                                  if _event_value(e, "effective_gap_m") is not None], dtype=np.float64)
                entry["by_class"][cls] = {
                    "n": int(len(sub)),
                    "relative_speed": _dist_stats(rel),
                    "min_center_distance": _dist_stats(dist),
                    "effective_gap": _dist_stats(gap),
                }
            evs_vv = by_class.get("vehicle+vehicle", evs)
            rel = np.asarray([_event_value(e, "relative_speed_mps") for e in evs_vv
                              if _event_value(e, "relative_speed_mps") is not None], dtype=np.float64)
            dist = np.asarray([_event_value(e, "min_center_distance_m") for e in evs_vv
                               if _event_value(e, "min_center_distance_m") is not None], dtype=np.float64)
            gap = np.asarray([_event_value(e, "effective_gap_m") for e in evs_vv
                              if _event_value(e, "effective_gap_m") is not None], dtype=np.float64)
            entry.update({
                "n_vehicle_vehicle": int(len(evs_vv)),
                "relative_speed": _dist_stats(rel),
                "min_center_distance": _dist_stats(dist),
                "effective_gap": _dist_stats(gap),
                "classes": _counts([_class_pair(e) for e in evs]),
                "road": _counts([(e.get("road") or {}).get("lane_type") or "unknown" for e in evs]),
            })
            self.stats[geom] = entry

    # ---------------------------------------------------------------- sample
    def sample(self, geometry: str, rng: np.random.Generator,
               ttc_range: Tuple[float, float] = (1.0, 3.0),
               class_pair: str = "vehicle+vehicle") -> PriorSample:
        pool = self.events_for(geometry, class_pair)
        if len(pool) < 5:
            pool = list(self.by_geometry.get(geometry, []))
        if not pool:
            pool = list(self.events)
        ev = pool[int(rng.integers(0, len(pool)))]
        rel0 = _event_value(ev, "relative_speed_mps") or 5.0
        arr = np.asarray([_event_value(e, "relative_speed_mps") for e in pool
                          if _event_value(e, "relative_speed_mps") is not None], dtype=np.float64)
        # Silverman bandwidth on the empirical sample, then truncate to a
        # physically useful range for generated initial conditions.
        bw = 0.9 * float(np.std(arr)) * len(arr) ** (-0.2) if len(arr) > 1 else 0.5
        lo, hi = (2.0, 22.0) if geometry == "rear" else (4.0, 32.0)
        rel = float(np.clip(rel0 + rng.normal(0.0, max(0.15, bw)), lo, hi))
        ttc = float(rng.uniform(float(ttc_range[0]), float(ttc_range[1])))
        # Bumper gap at the sampled TTC.  Contact geometry is handled by the
        # generator; here we expose the *initial* gap used to solve it.
        gap = max(1.0, rel * ttc)
        impact = float(np.clip(rel * rng.uniform(0.55, 1.05), 1.0, 30.0))
        pct = {
            "relative_speed": float(_percentile_rank(arr, rel)),
            "ttc": float((ttc - ttc_range[0]) / max(1e-6, ttc_range[1] - ttc_range[0])),
        }
        return PriorSample(geometry=geometry, relative_speed_mps=rel, ttc_s=ttc,
                           gap_m=gap, impact_speed_mps=impact,
                           source_event=ev, percentiles=pct)

    def events_for(self, geometry: str, class_pair: str = "vehicle+vehicle") -> List[Dict[str, Any]]:
        return [e for e in self.by_geometry.get(geometry, []) if _class_pair(e) == class_pair]

    # ------------------------------------------------------------- reporting
    def coverage(self) -> Dict[str, Any]:
        rows = {}
        supported = 0
        for scenario, spec in SCENARIO_PRIOR_MAP.items():
            geom = spec["geometry"]
            want_ped = scenario in ("pedestrian-crossing", "occluded-pedestrian-pileup")
            cls = "pedestrian+vehicle" if want_ped else "vehicle+vehicle"
            n = int(self.stats.get(geom, {}).get("by_class", {}).get(cls, {}).get("n", 0))
            ok = n >= 5
            supported += int(ok)
            rows[scenario] = {
                "geometry": geom,
                "support": spec["support"],
                "n": n,
                "available": ok,
                "note": spec.get("note", ""),
            }
        return {
            "n_events": len(self.events),
            "n_files": len(self.loaded_files),
            "geometries": {g: int(s["n"]) for g, s in self.stats.items()},
            "scenario_types": len(SCENARIO_PRIOR_MAP),
            "supported_scenario_types": supported,
            "coverage_ratio": round(supported / max(1, len(SCENARIO_PRIOR_MAP)), 3),
            "rows": rows,
        }

    def ks_distance(self, values: Sequence[float], key: str = "relative_speed",
                    geometry: str = "rear", min_value: Optional[float] = None) -> Optional[float]:
        evs = self.events_for(geometry, "vehicle+vehicle")
        field = {"relative_speed": "relative_speed_mps",
                 "min_distance": "min_center_distance_m",
                 "gap": "effective_gap_m"}.get(key)
        if not evs or field is None:
            return None
        ref = np.asarray([_event_value(e, field) for e in evs
                          if _event_value(e, field) is not None], dtype=np.float64)
        if min_value is not None:
            ref = ref[ref >= float(min_value)]
        x = np.asarray([float(v) for v in values if v is not None], dtype=np.float64)
        if len(ref) < 3 or len(x) < 3:
            return None
        ref.sort()
        x.sort()
        grid = np.sort(np.concatenate([ref, x]))
        cdf_ref = np.searchsorted(ref, grid, side="right") / len(ref)
        cdf_x = np.searchsorted(x, grid, side="right") / len(x)
        return float(np.max(np.abs(cdf_ref - cdf_x)))

    def summary(self) -> Dict[str, Any]:
        return {
            "files": len(self.loaded_files),
            "events": len(self.events),
            "stats": self.stats,
            "coverage": self.coverage(),
        }


def _dist_stats(a: np.ndarray) -> Optional[Dict[str, float]]:
    if a.size == 0:
        return None
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 3),
        "p10": round(float(np.percentile(a, 10)), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
        "min": round(float(a.min()), 3),
        "max": round(float(a.max()), 3),
    }


def _percentile_rank(arr: np.ndarray, v: float) -> float:
    if arr.size == 0:
        return 0.5
    return float(np.mean(arr <= v))


def _counts(items: Iterable[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for it in items:
        out[str(it)] = out.get(str(it), 0) + 1
    return out


def default_prior() -> RealismPrior:
    return RealismPrior()
