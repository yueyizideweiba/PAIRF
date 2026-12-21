"""Receding-horizon predictor tests against explicit time stepping."""
import unittest
import numpy as np
from experiments.solver.pairf import distance, margins, filter_brake

class PairfTest(unittest.TestCase):
    def test_stopped(self):
        np.testing.assert_allclose(distance(6.,-6.,np.array([0.,.5,1.,3.])),[0.,2.25,3.,3.])
        np.testing.assert_allclose(distance(6.,0.,np.array([0.,1.])),[0.,6.])

    def test_projection_and_ties(self):
        f=np.array([[.1,1.,1.,5.],[.1,.3,.7,4.],[3.,3.,3.,3.],[.4,.9,.9,.6]])
        r=np.array([[5.,4.,2.,1.],[4.,3.,1.,.6],[3.,3.,3.,.1],[1.,1.,1.,1.]])
        np.testing.assert_array_equal(filter_brake([3.,2.,6.,6.],f,r),[2.,4.,4.,2.])

    def test_direct_rollout(self):
        # No neighbor comes to rest in this fixture. Stopping handled in test_stopped.
        rng=np.random.default_rng(288)
        for delay in [0,35,55]:
            v=rng.uniform(19.,30.,(5,3))
            gap=rng.uniform(7.,16.,(5,2))
            queue=-rng.choice([0.,2.,4.,6.],(5,delay))
            accel=rng.uniform(-6.,0.,5)
            rear=np.array([-7.,-2.,0.,1.,-.3])
            f,b=margins(v,gap,accel,rear,queue)
            for n in range(5):
                for k in range(4):
                    y=np.array([0.,gap[n,0],-gap[n,1]])
                    speed=v[n].copy();a=accel[n];values=[]
                    for i in range(150):
                        cmd=queue[n,i] if i<delay else -2.*k
                        a+=np.clip(cmd-a,-.4,.4)
                        other=np.clip(rear[n],-6.,0.) if i<40 else -6.
                        next_v=np.maximum(0.,speed+.02*np.array([a,-6.,other]))
                        y+=.01*(speed+next_v)
                        speed=next_v
                        if i>=delay:values.append((y[1]-y[0],y[0]-y[2]))
                    np.testing.assert_allclose([f[n,k],b[n,k]],np.min(values,axis=0),atol=1e-10)

    def test_queue_changes_gaps(self):
        args=([[22.,20.,22.]],[[12.,12.]],[0.],[0.])
        q=np.zeros((1,35))
        f0,b0=margins(*args,q)
        f1,b1=margins(*args,q-6.)
        self.assertTrue((f1>=f0).all() and (b1<=b0).all())
        self.assertGreater((f1-f0).max(),1.)
        self.assertGreater((b0-b1).max(),1.)
        for q in [np.zeros((1,150)),np.array([[np.nan]]),np.zeros(2)]:
            with self.assertRaises(ValueError):margins(*args,q)
