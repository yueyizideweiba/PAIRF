"""Unit tests independent of the drone recordings, with hand-checkable geometry."""
from types import SimpleNamespace as NS
import numpy as np
import unittest
from experiments.solver.path_contact import inputs, quadrature, ref, draws
from experiments.solver.paired_braking import solve_online

def car(x=0,z=0,yaw=0):
    return NS(velocity=(0.,0.),position=(x,z),yaw=yaw,dimensions=(2.,1.5,4.))

def forecast(o):
    xy=np.broadcast_to(o.position,(8,15,2)).copy()
    cov=np.zeros((8,15,3))
    return xy,cov,np.array([1.]+[0.]*8)

class ContactTests(unittest.TestCase):
    def test_constant_event_is_counted_once(self):
        o=car(2,0)
        xy,cv,p=forecast(o)
        cv[:,:,[0,2]]=.01
        s,_=inputs([car()],[o],[(xy,cv,p)],steps=15)
        one,ever=ref(s)
        np.testing.assert_allclose(one,.5)
        np.testing.assert_allclose(ever,.5)
        np.testing.assert_allclose(quadrature(s,[[0.,0.]]),.5)

    def test_empty_corner(self):
        # Center in the outer axis-aligned box but outside the octagonal sum.
        o=car(3.,-4.,np.pi/4)
        s,_=inputs([car()],[o],[forecast(o)])
        self.assertEqual(ref(s,rectangle=True)[1][0,0,-1],1)
        self.assertEqual(ref(s)[1][0,0,-1],0)
        self.assertEqual(quadrature(s,[[0.,0.]])[0,0,0],0)

    def test_stationary_heading_and_time(self):
        o=car(0.,7.)
        xy,cv,p=forecast(o)
        xy[:,:,0]=np.arange(15)*.001
        s,_=inputs([car()],[o],[(xy,cv,p)])
        np.testing.assert_equal(s[...,4],0)
        self.assertTrue((np.diff(ref(s)[1],axis=-1)>=0).all())
        self.assertLess(np.linalg.norm(draws(1024),axis=-1).max(),6)

    def test_online_envelopes_and_strict_observation(self):
        e=car();e.velocity=(0.,5.)
        o=car(0,13)
        xy,cv,p=forecast(o)
        modes=[NS(xy=x,prob=a,meta=dict(cov_profile=dict(cov=v,source='conformal'))) for x,v,a in zip(xy,cv,p)]
        ctx=NS(tracks={0:{10:e},1:{10:o}},dataset='inD',recording_id=12,frame=10,ego_id=0)
        b=NS(ego_id=1,recording_id=12,frame=10,dataset='inD',dt=.2,check=lambda:None,modes=modes,p_unknown=0.)
        r=solve_online(ctx,{1:b})
        self.assertEqual(r['R0'],1)
        self.assertEqual(r['Ag'],0)
        self.assertTrue(r['Ae']<=r['Ac']<=r['R0'])
        self.assertTrue(r['Ae']<=r['Ag']<=r['R0'])
        self.assertEqual(r['delta'],1.)
        self.assertTrue(r['budget_met'])
        ctx.future_ground_truth={}
        with self.assertRaises(ValueError):solve_online(ctx,{1:b})

    def test_malformed_predictions(self):
        o=car()
        xy,cv,p=forecast(o)
        with self.assertRaises(ValueError):inputs([o],[o],[(xy,cv,p*2)])
        with self.assertRaises(ValueError):inputs([o],[o],[(xy*float('nan'),cv,p)])
if __name__=='__main__':unittest.main()
