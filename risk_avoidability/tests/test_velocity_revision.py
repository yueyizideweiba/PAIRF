import unittest
import numpy as np
import torch
from experiments.levelx_adapter import _accel
from experiments.prediction.metrics import min_ade_fde
from experiments.prediction.qtp_velocity import VelocityQTP
from experiments.solver.analytic_contact import _joint_rect_prob
from experiments.solver.paired_braking import choose,longitudinal


class TestVelocityRevision(unittest.TestCase):
    def test_independent_minima(self):
        r=min_ade_fde([dict(xy=[[0,0],[0,0],[3,0]],mode_id=1),
                       dict(xy=[[5,0],[4,0],[0,0]],mode_id=2)],np.zeros((3,2)))
        self.assertEqual((r['min_ade'],r['min_fde'],r['fde_at_min_ade']),(1,0,3))

    def test_wide_quadrature(self):
        v=_joint_rect_prob(*[np.array([x]) for x in (5,2,0,0,.01,.01,.3)])
        self.assertAlmostEqual(float(v[0]),1.,places=7)

    def test_no_future_acceleration(self):
        h={i:dict(vx=v,vz=v) for i,v in enumerate([0,1,1000])}
        self.assertEqual(_accel(h,1,25),(25.,25.))

    def test_short_history_and_standstill(self):
        net=VelocityQTP()
        q=net(torch.zeros(1,2,1,14),torch.ones(1,2,1,dtype=torch.bool),None,None,None,
              torch.zeros(1,dtype=torch.long),torch.zeros(1,2),domain_id=torch.zeros(1,dtype=torch.long),
              scale_m=torch.tensor([10.]))
        self.assertTrue(torch.all(q['quantiles'].diff(dim=-1)>0))
        self.assertEqual(q['quantiles'].shape,(1,8,15,2,3))
        self.assertTrue(torch.isfinite(q['logits']).all())

    def test_physics(self):
        t=np.arange(51)/10
        d=longitudinal([0.,1.,10.],t)
        np.testing.assert_allclose(d[2,0,0],10*t)
        self.assertTrue((np.diff(d,axis=-1)>=-1e-10).all())
        self.assertTrue((d[:,0]<=d[:,1]+1e-10).all())
        self.assertTrue((d[0]==0).all())

    def test_guard_and_fallback(self):
        x=np.array([[[.7,0],[.01,.03],[.2,0]],[[.7,0],[.01,.03],[.4,0]]])
        r=choose(x)
        self.assertFalse(r['feasible'].any())
        self.assertEqual((r['selected'],r['unguarded']),(2,1))
        self.assertEqual(choose(x,transfer=.04)['selected'],1)
        with self.assertRaises(ValueError):choose(np.full_like(x,np.nan))

    def test_invalid_domain_cadence_and_budget(self):
        from types import SimpleNamespace
        from experiments.prediction.predictor_qtp import PredictorQTP, PredictionError
        model=PredictorQTP.__new__(PredictorQTP)
        model.velocity_decoder=True
        for ds,fps in [('Waymo',25),('inD',10),('inD',25)]:
            ctx=SimpleNamespace(fps=fps,dataset=ds,history_frames=[1,3],frame=3)
            with self.assertRaises(PredictionError): model.predict(ctx)
        with self.assertRaises(ValueError): choose(np.ones((1,3,2)),transfer=-1)

    def test_crossing_program_and_observation_deadline(self):
        from revision.continuity import check,matrices
        from revision.information import bayes
        case=dict(ego_distance=31.5,other_distance=22.5,acc=1.5)
        for n,deadline in [(7,.5),(35,.6)]:
            margin,last=check(case,n,matrices(n,-4.,4.))
            self.assertTrue(margin<0)
            self.assertAlmostEqual(last,deadline)
        self.assertAlmostEqual(float(bayes(1.5,.6,.5)),.22662735,places=6)
        self.assertEqual(float(bayes(1.5,.6,.6)),.5)
