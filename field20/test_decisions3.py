import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import loop
from maneuver import classify,comfort
from road_data import features
import shapely as sh
class Tests(unittest.TestCase):
    def test_road_probes_and_rotation(self):
        p=np.zeros((1,20,7));p[0,:,5]=5
        nb=np.full((1,4,7),np.nan)
        x,m,R,y,v=features(p,np.ones((1,20),bool),nb,'inD',sh.box(-4,-2,15,2))
        assert x.shape==(1,151) and m.shape==(1,120)
        assert m.sum()==35 and not m[0,-15:].any()
        np.testing.assert_allclose([1.,0.],R[0,:,0],atol=1e-7)
    def test_bound(self):
        q=pd.read_csv(Path(__file__).parent/'study/actions3.csv.gz')
        self.assertEqual(len(q),299960)
        for suffix in ('','p'):
            w=q['w'+suffix].values;h=q['h'+suffix].values
            assert (h>=0).all() and (w+2e-6>=h).all() and (h+2e-6>=q['g'+suffix].values).all()
            assert (h[::20]==0).all()
    def test_tier(self):
        rng=np.random.default_rng(3)
        w=rng.uniform(0,.2,(1000,20));h=w*rng.random(w.shape);h[:,0]=0
        wp=w*1.2;hp=h*1.2
        valid=rng.random(w.shape)>.4;valid[:,0]=True
        z=np.stack([w,h,wp,hp]);a=loop.select(z,valid,'pair')
        f=.5*(w+wp);c,e,status,_=classify(f,valid)
        i=np.arange(len(a))
        assert valid[i,a].all() and (a[status==0]==0).all()
        assert comfort[a[status<=1]].all()
        assert (f[i,a]<=np.where(e<=.05,.05,e+.02)+1e-8).all()
        assert (loop.select(z,valid,'brake')<4).all()
    def test_reselection(self):
        w=np.full((1,20),.99);h=np.zeros_like(w)
        w[0,[1,4]]=[.024,.019];h[0,4]=.018
        z=np.stack([w,h,w,h])
        self.assertEqual(loop.select(z,w>0,'nopair')[0],4)
        self.assertEqual(loop.select(z,w>0,'pair')[0],1)
    def test_lag(self):
        x,y,a=loop.paths(np.array([10.]),np.zeros(1),np.zeros(1),np.zeros((1,18)),np.zeros((1,75)),18)
        np.testing.assert_allclose(x[0,:,:18],np.tile(.4*np.arange(1,19),(20,1)))
        assert not y[0,:,:18].any() and np.abs(y[0,16]).max()>1.
        assert x[0,3,-1]<x[0,0,-1]
    def test_batch_equivalence(self):
        b=loop.generate('cross',512,90452).iloc[[66,79,177]]
        par=loop.S(**{k:v.to_numpy() for k,v in b.items()})
        hist=np.stack([loop.initial(-.04*j,par,True) for j in range(19,-1,-1)],1)
        x=loop.batch(hist,True)
        for j in range(len(hist)):
            for v,w in zip(loop.batch(hist[j:j+1],True),x):
                np.testing.assert_allclose(v,w[j*3:j*3+3],atol=.0002,rtol=.0002)
if __name__=='__main__':unittest.main()
