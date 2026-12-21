"""Run from the risk_avoidability root with field20/env21.sh and field25 in PYTHONPATH."""
from pathlib import Path
import runpy
import unittest
import numpy as np
queue=runpy.run_path(str(Path(__file__).with_name('queue26.py')))['queue']

def inputs():
    # At t=0, E and R travel at 10 m/s with a 0.50 m body gap.
    # Prior distinct spacings distinguish the command due at the next tick.
    # The warm-up stencil is deliberately synthetic, used to test indexing.
    t=.04*np.arange(-40,1)
    n=32
    x=np.zeros((n,41,4,5))
    x[:,:,:3,4]=np.pi/2
    x[:,:,:3,2]=10.
    x[:,:,2,0]=10*t-5.1
    x[:,:,0,0]=x[:,:,2,0]+35.-t*35.
    x[:,-1,0,0]=0.
    x[:,:,1,0]=200.+10*t
    x[:,:,3,0]=400.
    x[:,:,3,1]=-400.
    x[:,:,3,3]=1.
    ahead=np.broadcast_to(.40*np.arange(1,76),(n,28,75)).copy()
    return x,(ahead,np.zeros_like(ahead),np.zeros_like(ahead)),np.arange(n)

class QueueChecks(unittest.TestCase):
    def test_delay_and_join(self):
        x,p,lag=inputs()
        a,b,w=queue(x,p,lag)
        # C++ std::round on nonnegative arguments rounds half up.
        j=40-2*((lag+1)//2)
        d=x[lag,j,0,0]-x[lag,j,2,0]
        acc=np.maximum(-6.,-3.*(25./d)**2)
        # R brakes and never exceeds its free speed. Peak near-score is at tick one.
        clearance=.5-.5*.08**2*acc
        expected=.5*(1.-clearance/1.5)
        for score in (a,b):
            v=score[...,1]
            np.testing.assert_allclose(v,np.broadcast_to(expected[:,None,None],v.shape),rtol=0,atol=1e-10)
        np.testing.assert_allclose(w.sum(1),1.)
        np.testing.assert_allclose(w[:,:15],.7/15)
        np.testing.assert_allclose(w[:,15:],.3/15)
    def test_batch_and_action_order(self):
        x,p,lag=inputs()
        p[0][:,1::2]*=.90
        p[1][:,1::3]=np.linspace(0.,2.4,75)
        perm=np.random.default_rng(257).permutation(32)
        cols=np.random.default_rng(417).permutation(28)
        v=queue(x,p,lag)
        u=queue(x[perm],tuple(q[perm][:,cols] for q in p),lag[perm])
        for i,(a,b) in enumerate(zip(v,u)):
            np.testing.assert_array_equal(a[perm][:,:,cols] if i==0 else a[perm],b)
    def test_no_reads_beyond_prefix(self):
        x,p,lag=inputs()
        # A contiguous one-case prefix is a view, so C++ sees the same base
        # address as the padded storage. Change all unobserved states.
        raw=np.concatenate([x[:1],np.repeat(x[:1,-1:],150,axis=1)],axis=1)
        for step in range(0,110,10):
            raw[:,41:]=x[0,-1]
            k=41+step
            args=(raw[:,:k],tuple(q[:1] for q in p),lag[6:7])
            self.assertTrue(args[0].flags.c_contiguous)
            v=queue(*args)
            raw[:,k:]=np.nan
            for a,b in zip(v,queue(*args)):
                np.testing.assert_array_equal(a,b)

if __name__=='__main__':unittest.main(verbosity=2)
