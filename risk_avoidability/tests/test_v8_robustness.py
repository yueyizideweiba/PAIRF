# -*- coding: utf-8 -*-
"""v8 robustness: the rounD frame-25812 velocity jump must degrade to CV."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.prediction import training_data as TD  # noqa: E402
from experiments.prediction.graph_builder import GraphSample, Normalizer  # noqa: E402


class TestV8Robustness(unittest.TestCase):
    def test_velocity_jump_does_not_enter_ca_base(self):
        T, N, F = 2, 2, 14
        nf = np.zeros((T, N, F), dtype=np.float32)
        nm = np.ones((T, N), dtype=bool)
        ei = np.zeros((T, 2, 1), dtype=np.int64)
        ef = np.zeros((T, 1, 8), dtype=np.float32)
        em = np.ones((T, 1), dtype=bool)
        # ego speed jumps from 0 to 60 m/s between two frames
        nf[-1, 0, 2] = 60.0 / 10.0
        g = GraphSample(node_feat=nf, node_mask=nm, edge_index=ei, edge_feat=ef,
                        edge_mask=em, ego_index=0, track_ids=(0, 1),
                        normalizer=Normalizer(origin=(0.0, 0.0), yaw=0.0, scale_m=10.0),
                        frames=(0, 1), meta={"graph_version": "test"})
        s = type("S", (), {"graph": g, "gt_xy": np.zeros((25, 2), dtype=np.float64),
                           "meta": {"dataset": "rounD", "fps": 10.0}})()
        b = TD.batch_tensors([s])
        self.assertEqual(float(b["ego_acc_local"].abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
