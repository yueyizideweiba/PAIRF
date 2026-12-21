"""Analytical, integration and controller ablations for the continuous PAIRF score."""
import unittest
from types import SimpleNamespace as S
import numpy as np
from experiments.solver.exposure import query,reference,weights,rollout,select
from experiments.solver.path_contact import inputs,quadrature

def sample():
    ego=S(position=(.0,0.),velocity=(10.,0.),yaw=np.pi/2,dimensions=(2,1.5,4))
    other=S(position=(10.,-6.),velocity=(0.,5.),yaw=0.,dimensions=(2,1.5,4))
    t=.2*np.arange(1,16)
    center=np.tile(np.c_[t*0+10,-6+5*t],(8,1,1))
    cov=np.tile([.6,.15,.4],(8,15,1))
    return inputs([ego],[other],[(center,cov,np.ones(9)/9)])[0]

class ExposureTests(unittest.TestCase):
    def test_geometry(self):
        s=sample()[:,:1,:1,:1].copy()
        s[...,11]=1
        s[...,[0,1,2,3,6,15]]=0.
        # Crossed rectangles have a common 3 m half-support on both axes.
        g=[[0,0],[3,0],[3,3],[0,6]]
        h,e=query(s,g)
        np.testing.assert_array_equal(h.ravel(),[1,1,1,0])
        np.testing.assert_allclose(e.ravel(),[1,.5,.5,1/16],atol=1e-6)

    def test_equal_contact_unequal_exposure(self):
        s=sample()[:,:1,:1,:3].copy()
        s[...,11]=1;s[...,[0,1,2,3,6,15]]=0.
        s[...,0]=[0.,30.,30.]
        seq=np.concatenate([s,s[:,:,:,::-1],s*1.],axis=1)
        seq[:,2,...,0]=0
        h,e=query(seq)
        np.testing.assert_array_equal(h.ravel(),np.ones(3))
        np.testing.assert_allclose(e.ravel(),[weights(3)[0],weights(3)[-1],1],atol=1e-6)

    def test_reference(self):
        s=sample()
        grid=np.array([[0.,0.],[1.3,-1.2],[-7.,-.5],[5.,4.]])
        for n in (32,64):
            v=query(s,grid,n)
            np.testing.assert_allclose(v,reference(s,grid,n),atol=1e-6)
            np.testing.assert_allclose(v[0],quadrature(s,grid,n),atol=1e-6)
        with self.assertRaises(ValueError):query(s,[[np.nan,0]])

    def test_queued(self):
        path=rollout([3.,15.],[0.,0.],np.zeros((2,35)))
        np.testing.assert_allclose(path[:,0],np.array([[3.],[15.]])*np.arange(1,76)*.04)
        np.testing.assert_allclose(path[:,:,:17],np.repeat(path[:,:1,:17],4,1))
        self.assertTrue((np.diff(path,axis=1)<1e-8).all())
        self.assertTrue((np.diff(path,axis=2)>=-1e-8).all())

    def test_only_continuous_score_breaks_tie(self):
        z=np.zeros((1,4,2))
        e=np.array([[[.5,.02],[.2,.01],[.3,.1],[.15,.21]]])
        f=np.full((1,4),4.)
        self.assertEqual(select(f,f,z,e,'gap')[0],0)
        self.assertEqual(select(f,f,z,e,'hard')[0],0)
        self.assertEqual(select(f,f,z,e,'full')[0],1)
        # Any alternative that violates the common constraint is excluded.
        b=np.array([[4.,0.,0.,0.]])
        self.assertEqual(select(f,b,z,e,'full')[0],0)
        # Infeasible fallback is the same even if the exposure favors another command.
        b=np.array([[-2.,-.4,.2,-1.]])
        self.assertEqual(select(f,b,z,e,'full')[0],2)
