# -*- coding: utf-8 -*-
"""Learned KG edge reliability κ.

κ = P(the edge becomes a real conflict within the horizon | online features).
It is a reliability weight, not a free correction gain. Training labels are
offline future pair distances; inference uses only current node/edge attrs.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np

REL = ("front", "rear", "left", "right", "other")
FEATURES = ["dist_norm", "closing_norm", "a_req_norm"] + ["rel_" + r for r in REL]


def feature_vector(e: Dict[str, Any], nodes: Dict[str, Any]) -> List[float]:
    na, nb = nodes.get(e["a"], {}), nodes.get(e["b"], {})
    va = na.get("vel") or [0.0, 0.0]
    vb = nb.get("vel") or [0.0, 0.0]
    dx = (nb.get("pos") or [0, 0])[0] - (na.get("pos") or [0, 0])[0]
    dz = (nb.get("pos") or [0, 0])[1] - (na.get("pos") or [0, 0])[1]
    d = max(1e-6, math.hypot(dx, dz))
    closing = max(0.0, ((va[0] - vb[0]) * dx + (va[1] - vb[1]) * dz) / d)
    rel = e.get("relation") or "other"
    return ([min(2.0, d / 40.0), min(2.0, closing / 20.0),
             min(2.0, float(e.get("a_req") or 0.0) / 5.0)]
            + [1.0 if rel == r else 0.0 for r in REL])


def _path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "kappa_model.npz")


def load_model() -> Optional[Dict[str, Any]]:
    p = _path()
    if not os.path.isfile(p):
        return None
    z = np.load(p)
    return {"mean": z["mean"], "std": z["std"], "coef": z["coef"],
            "intercept": float(z["intercept"]), "meta": json.loads(str(z["meta"]))}


def predict(e: Dict[str, Any], nodes: Dict[str, Any],
            model: Optional[Dict[str, Any]] = None) -> Optional[float]:
    m = model or load_model()
    if m is None:
        return None
    x = (np.asarray(feature_vector(e, nodes), dtype=np.float64) - m["mean"]) / m["std"]
    z = float(np.dot(m["coef"], x) + m["intercept"])
    return float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z)))))
