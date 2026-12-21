import unittest
from types import SimpleNamespace

import numpy as np

from tools.paired_scene_risk import field_scores, tier


class PairedSceneRiskTests(unittest.TestCase):
    def test_field_samples_agents_at_the_same_future_instant(self):
        state = SimpleNamespace(position=[0.0, 0.0], yaw=0.0, dimensions=[2.0, 1.5, 4.0])
        ctx = SimpleNamespace(frame=4, ego_id=1, tracks={i: {4: state} for i in (1, 2, 3)})
        def batch(x_coords):
            mode = SimpleNamespace(xy=[[x, 0] for x in x_coords], prob=1.0,
                                   meta={"cov_profile": {"cov": [[1.0, 0.0, 1.0]]*2}})
            return SimpleNamespace(modes=[mode])
        probes = np.array([[0., 0.], [100., 0.]])
        separated = field_scores(ctx, {2: batch([0, 100]), 3: batch([100, 0])}, probes)
        simultaneous = field_scores(ctx, {2: batch([100, 0]), 3: batch([100, 0])}, probes)
        assert np.allclose(separated, [1., 1.])
        assert np.allclose(simultaneous, [2., 0.])


    def test_action_tiers_use_inclusive_budget_and_keep_first(self):
        assert tier(.05, .2, .1, .05) == "keep"
        assert tier(.9, .05, .02, .05) == "comfort"
        assert tier(.9, .051, .05, .05) == "emergency_only"
        assert tier(.9, .08, .051, .05) == "none"
