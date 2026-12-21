import unittest

import torch

from experiments.prediction.qtp_refinement import MotionRefinement, maneuver_label


class MotionRefinementTests(unittest.TestCase):
    def test_new_head_starts_at_base_and_keeps_quantiles_ordered(self):
        torch.manual_seed(3)
        head = MotionRefinement(16, 5, width=16)
        q = torch.randn(2, 3, 5, 2, 3).sort(-1).values
        logits = torch.randn(2, 4)
        args = (torch.randn(2, 16), torch.randn(2, 33), q, logits,
                torch.randn(2, 5, 2), torch.tensor([3., 50.]))
        out = head(*args)
        torch.testing.assert_close(out["quantiles"], q)
        torch.testing.assert_close(out["logits"], logits)
        with torch.no_grad():
            head.decode[-1].bias.fill_(1.0)
        out = head(*args)
        self.assertTrue((out["quantiles"].diff(dim=-1) >= 0).all())
        torch.testing.assert_close(out["logits"].softmax(-1)[:, -1],
                                   logits.softmax(-1)[:, -1])

    def test_one_visible_frame_has_no_observed_lag(self):
        nodes = torch.ones(2, 1, 1, 14)
        mask = torch.ones(2, 1, 1, dtype=torch.bool)
        features = MotionRefinement.history_features(nodes, mask, 0, torch.zeros(2, 2),
                                                     torch.ones(2))
        self.assertEqual(features.shape, (2, 33))
        self.assertTrue(torch.isfinite(features).all())
        self.assertTrue((features[:, 3:] == 0).all())

    def test_maneuver_labels_rotate_with_motion_direction(self):
        cv = torch.tensor([[0., 2.]]).repeat(5, 1)
        offset = torch.tensor([[0., 0.], [0., 2.], [0., -2.], [-2., 0.], [2., 0.]])
        torch.testing.assert_close(maneuver_label(cv+offset, cv, torch.ones(5)), torch.arange(5))
