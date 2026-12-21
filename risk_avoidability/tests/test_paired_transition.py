import unittest
from unittest.mock import patch
import numpy as np
from experiments.solver.paired_braking import choose, longitudinal
from experiments.solver.path_contact import quadrature, ref

class TestPairedTransition(unittest.TestCase):
    def test_hidden_new_event(self):
        # With two equiprobable futures, action one swaps which one hits.
        s=np.zeros((1,2,2,3,16),dtype='f')
        s[...,5]=1;s[...,7:11]=1;s[...,11]=.5;s[...,12:15]=2
        s[0,0,0,:,0]=4;s[0,1,1,:,0]=4
        g=[[0.,0.],[.5,0.],[10.,0.]]
        expected=[np.array([[[.5,.5,0],[.5,.5,0]]]),np.array([[[0.,0.,0.],[.5,.5,0.]]])]
        np.testing.assert_allclose(quadrature(s,g,transitions=True),expected)
        with patch('torch.cuda.is_available',return_value=False):
            np.testing.assert_allclose(quadrature(s,g,transitions=True),expected)

    def test_policy_nesting_and_bounds(self):
        x=np.array([[[.5],[.04],[.01]]])
        h=np.array([[[0.],[.03],[.01]]])
        self.assertEqual(choose(x)['selected'],1)
        self.assertEqual(choose(x,added=h)['selected'],2)
        with self.assertRaises(ValueError):choose(x,added=h+.2)
        with self.assertRaises(ValueError):choose(x[:,:,::-1],added=h[:,:,:0])

    def test_fine_grid_endpoints(self):
        t=np.arange(1,76)/25
        v=[0.,.3,4.,20.]
        x=longitudinal(v,t,delays=np.linspace(.7,1.1,21))
        np.testing.assert_allclose(x[:,[0,-1]],longitudinal(v,t))
        self.assertTrue((np.diff(x,axis=1)>=-1.e-12).all())

class TestForecastReadout(unittest.TestCase):
    def test_mode_is_not_always_medoid(self):
        import torch
        from experiments.prediction.qtp_velocity import expected_ade_choice
        x=torch.tensor([[[[0.,0.]],[[9.,0.]],[[10.,0.]]]])
        w=torch.tensor([[.4,.3,.3]])
        self.assertEqual(expected_ade_choice(x,w).item(),1)
        self.assertEqual(expected_ade_choice(x,w*.92).item(),1)
        self.assertEqual(expected_ade_choice(x.flip(1)+2,w.flip(1)).item(),1)
        with self.assertRaises(ValueError):expected_ade_choice(x,w*0)
