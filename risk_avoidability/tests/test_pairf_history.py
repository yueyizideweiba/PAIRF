import unittest
import numpy as np
from experiments.solver.pairf_history import follower_evidence


class TestFollowerEvidence(unittest.TestCase):
    @staticmethod
    def sample(delay=6, spacing=32., steps=41):
        x = np.zeros((1, steps, 4, 5))
        x[0, :, :3, 2] = 10.
        x[0, :, 0, 0] = np.arange(steps) * .4
        x[0, :, 1, 0] = 40. + x[0, :, 0, 0]
        x[0, 0, 2, 0] = -spacing
        pending = [0.] * delay
        for t in range(steps - 1):
            p, _, v = x[0, t, 2, :3]
            g = x[0, t, 0, 0] - p
            s = 10 + 1.5*v + v*(v-10)/np.sqrt(60)
            pending.append(np.clip(3*(1-(v/10)**4-(s/g)**2), -6, 3))
            u = max(0, v + pending[t]*.04)
            x[0, t+1, 2, :3] = (p + .02*(v+u), 0., u)
        return x

    def test_prefix_only(self):
        x = self.sample()
        self.assertFalse(follower_evidence(x[:, :10]).accepted[0])
        a = follower_evidence(x[:, :11])
        self.assertTrue(a.accepted[0])
        self.assertEqual((int(a.lag_ticks[0]), int(a.informative[0])), (6, 4))
        self.assertLess(a.rms[0], 1.e-10)
        x[:, 11:, 2, 2] += 1.
        self.assertFalse(follower_evidence(x).accepted[0])
        self.assertTrue(follower_evidence(x[:, :11]).accepted[0])

    def test_saturated_unobserved_late_and_missing(self):
        x = self.sample()
        x[:, 20, 2, 0] = np.nan
        obs = np.concatenate([x, self.sample(32), self.sample(31, 6.), self.sample(41)])
        self.assertFalse(follower_evidence(obs).accepted.any())
        self.assertFalse(follower_evidence(obs[:, :1]).accepted.any())
        self.assertTrue(follower_evidence(self.sample(31)).accepted[0])

    def test_shape_and_vehicle_order(self):
        with self.assertRaises(ValueError):
            follower_evidence(np.zeros((1, 4, 5)))
        x = self.sample()
        x[:, :, 3] = np.nan
        self.assertTrue(follower_evidence(x).accepted[0])
