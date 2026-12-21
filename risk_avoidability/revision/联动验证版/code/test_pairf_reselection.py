import unittest
import numpy as np
from experiments.solver.pairf_reselection import reselect, upper_quarter


class TestPairf(unittest.TestCase):
    def setUp(self):
        self.s = np.zeros((1, 2, 3, 6))
        self.s[..., 3] = 1.  # impossible to change this pair
        self.s[0, 1, 1, 4] = 1.
        self.inputs = [np.array([[.9, .02, .03]]), self.s, np.zeros_like(self.s[:, :, :1]),
                       [[.8, .2]], [[True]*3], [True, False, False], [0., .01, .01],
                       [False, True, True]]

    def test_tail_and_unchangeable_pair(self):
        res = reselect(*self.inputs)
        self.assertAlmostEqual(res.increment[0, 1], .80)
        self.assertEqual((res.ego[0], res.chosen[0]), (1, 2))
        self.assertEqual(reselect(*self.inputs, mode='without').chosen[0], 1)

    def test_protection(self):
        for x in (1., .42):
            self.s[0, 1, 2, 1] = x
            self.assertFalse(reselect(*self.inputs).eligible[0, 2])
        self.assertEqual(reselect(*self.inputs, evidence=False).chosen[0], 1)

    def test_keep_steering_authority(self):
        self.inputs[0][0, 0] = .04
        self.assertFalse(reselect(*self.inputs).eligible[0, 1:].any())

    def test_infeasible_and_bad_inputs(self):
        self.inputs[0][:] = .9
        self.assertTrue(np.array_equal(reselect(*self.inputs).eligible, [[True,False,False]]))
        self.inputs[3] = [[.8,.8]]
        with self.assertRaises(ValueError):
            reselect(*self.inputs)
