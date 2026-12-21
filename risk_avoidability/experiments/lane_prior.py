# -*- coding: utf-8 -*-
"""Learned lane-occupancy prior π_lane.

Training labels are **offline only**: for a lane candidate at the current frame,
label=1 if a real non-ego participant enters within 2 m of that lane centerline
during the future horizon. Inference uses only online features (distance,
bearing/heading alignment, lane width, ego speed, local participant count).
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

FEATURES = ("dist_norm", "abs_bearing", "lane_align", "width_norm",
            "ego_speed_norm", "near_participants")
OCC_FEATURES = ("dist_norm", "abs_bearing", "lane_align", "width_norm",
                "ego_speed_norm", "near_participants", "blocked",
                "nearest_other_norm", "lane_length_norm")


def feature_vector(dist_m: float, bearing_rad: float, lane_yaw: float,
                   ego_yaw: float, lane_width_m: float, ego_speed_mps: float,
                   near_participants: int) -> List[float]:
    return [min(1.5, float(dist_m) / 60.0),
            abs(float(bearing_rad)) / math.pi,
            abs(math.cos(float(lane_yaw) - float(ego_yaw))),
            min(2.0, float(lane_width_m) / 3.5),
            min(1.5, float(ego_speed_mps) / 20.0),
            min(1.0, float(near_participants) / 10.0)]


def _model_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    local = os.path.join(here, "lane_prior_model.npz")
    if os.path.isfile(local):
        return local
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(here))),
                        "pretrained", "lane_prior.npz")


def occupancy_feature_vector(dist_m: float, bearing_rad: float, lane_yaw: float,
                             ego_yaw: float, lane_width_m: float,
                             ego_speed_mps: float, near_participants: int,
                             blocked: bool, nearest_other_m: float,
                             lane_length_m: float) -> List[float]:
    return [min(1.5, float(dist_m) / 60.0),
            abs(float(bearing_rad)) / math.pi,
            abs(math.cos(float(lane_yaw) - float(ego_yaw))),
            min(2.0, float(lane_width_m) / 3.5),
            min(1.5, float(ego_speed_mps) / 20.0),
            min(1.0, float(near_participants) / 10.0),
            1.0 if blocked else 0.0,
            min(1.5, float(nearest_other_m) / 30.0),
            min(1.5, float(lane_length_m) / 50.0)]


def _occupancy_model_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    local = os.path.join(here, "lane_occupancy_model.npz")
    if os.path.isfile(local):
        return local
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(here))),
                        "pretrained", "lane_occupancy_model.npz")


def load_occupancy_model() -> Optional[Dict[str, Any]]:
    p = _occupancy_model_path()
    if not os.path.isfile(p):
        return None
    z = np.load(p)
    return {"mean": z["mean"], "std": z["std"], "coef": z["coef"],
            "intercept": float(z["intercept"]), "meta": json.loads(str(z["meta"]))}


def predict_occupancy(features: Sequence[float],
                      model: Optional[Dict[str, Any]] = None) -> Optional[float]:
    m = model or load_occupancy_model()
    if m is None:
        return None
    x = (np.asarray(features, dtype=np.float64) - m["mean"]) / m["std"]
    z = float(np.dot(m["coef"], x) + m["intercept"])
    return float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z)))))


def load_model(path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    p = path or _model_path()
    if not os.path.isfile(p):
        return None
    z = np.load(p)
    return {"mean": z["mean"], "std": z["std"], "coef": z["coef"],
            "intercept": float(z["intercept"]), "meta": json.loads(str(z["meta"]))}


def predict(features: Sequence[float], model: Optional[Dict[str, Any]] = None) -> Optional[float]:
    m = model or load_model()
    if m is None:
        return None
    x = (np.asarray(features, dtype=np.float64) - m["mean"]) / m["std"]
    z = float(np.dot(m["coef"], x) + m["intercept"])
    return float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z)))))
