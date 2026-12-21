import unittest
import numpy as np
import pandas as pd
import shapely as sh
from types import SimpleNamespace as S
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
if str(here) not in sys.path:sys.path.insert(0,str(here))
import maneuver as m
from decision import select
from experiments.solver.path_contact import ref
from tools import benchmark_risk_methods as old

def state(x=2.,z=3.,v=8.,yaw=.61):
    return S(position=(x,z),velocity=(v*np.sin(yaw),v*np.cos(yaw)),yaw=yaw,dimensions=(1.8,1.5,4.5))
class TestContact(unittest.TestCase):
    def test_kinematics(self):
        es=[state(v=v) for v in (0.,.1,2.,8.,18.,39.)]
        xy,y,theta,d=m.poses(es)
        self.assertEqual(xy.shape,(6,2,20,75,2))
        for i,e in enumerate(es):
            if i==0:self.assertTrue((theta[0]==0).all())
            self.assertTrue((abs(theta[i])<=.32+1e-9).all())
            self.assertTrue((np.diff(d[i],axis=-1)>=-1e-8).all())
            self.assertTrue((abs(np.diff(theta[i],axis=-1))<=.12*np.diff(d[i],axis=-1)+1e-9).all())
            self.assertTrue(np.allclose(theta[i,:,4:8],-theta[i,:,8:12]))
            self.assertTrue(np.allclose(theta[i,:,12:16],-theta[i,:,16:20]))
            for j,delay in enumerate([.7,1.1]):
                self.assertTrue((abs(theta[i,j,:,m.ts<=delay])<1e-9).all())
        self.assertTrue((m.B**2+m.L**2<(.72*9.81)**2).all())
    def test_obb_and_paired_integral(self):
        e=state();o=state(6.,12.,3.,-.3)
        pred=np.array(o.position)+np.arange(1,16)[:,None]*.2*np.array(o.velocity)
        p=(np.broadcast_to(pred,(8,15,2)),np.broadcast_to([.6,.15,.5],(8,15,3)),np.ones(9)/9)
        gt=np.c_[np.array(o.position)+m.ts[:,None]*np.array(o.velocity),np.full(75,o.yaw)]
        pos=m.poses([e])
        q,margin=m.transformed([(e,o,p,gt,None)],pos,np.array([0]))
        r,g=m.quadrature(q,[[0.,0.]],128,transitions=True)
        cpu=ref(q,n=128,transitions=True)
        np.testing.assert_allclose(r[...,0],cpu[0],atol=1e-5)
        np.testing.assert_allclose(g[...,0],cpu[1],atol=1e-5)
        s,_=m.inputs([e],[o],[p])
        np.testing.assert_allclose(q[:,[0,1,2,3,21,22,23],...,:12],s[...,:12],atol=2.e-5)
        self.assertTrue((g<=r+1e-6).all() and (g>=r-r[:,:1]-1e-6).all())
        def hull(p,t):
            f=np.stack([np.sin(t),np.cos(t)],-1)
            a=p[...,None,:]+f[...,None,:]*np.array([-1,1,1,-1])[:,None]*2.25
            return sh.polygons(a+f[...,None,::-1]*[1,-1]*np.array([1,1,-1,-1])[:,None]*.9)
        hits=sh.intersects(hull(pos[0],pos[1]),hull(gt[:,:2],gt[:,2])).any(-1)
        np.testing.assert_array_equal(margin<=0,hits.reshape(1,40))
        self.assertTrue(np.all(m.road_test([e],pos,sh.box(-50,-50,50,50))[0]))
        self.assertFalse(np.any(m.road_test([e],pos,sh.box(1.9,2.9,2.1,3.1))[0]))
    def test_levels(self):
        w=np.ones((5,20));valid=np.ones_like(w,bool)
        w[0,0]=.05;w[1,1]=.05;w[2,3]=.049;valid[4,0]=False
        phase,base,a=select(w,np.zeros_like(w),valid)
        self.assertEqual(phase.tolist(),[0,1,2,3,-1])
        self.assertEqual(a.tolist(),[0,1,3,0,-1])
        self.assertRaises(ValueError,select,w,w,valid)
        self.assertRaises(ValueError,select,w,w*0,valid,eta=-.1)
    def test_invariants(self):
        for test in (0,1):
            d=pd.read_csv(m.out/'integrated.csv.gz')
            d=d[d.site==test]
            data=pd.concat([m.recorded(ds,r) for ds,r in d.groupby(['ds','r']).groups])
            k=['ds','r','e','f']
            v=d[k].merge(data,on=k,validate='1:m')
            v=v.sort_values('action',kind='stable').sort_values(k,kind='stable')
            d=d.sort_values(k)
            W,H,O=[v[z].values.reshape(-1,20) for z in ['w','h','road']]
            y,b,a=select(W,H,O);i=np.arange(len(W))
            np.testing.assert_array_equal(d.a_tier,a)
            np.testing.assert_array_equal(d.phase,y)
            self.assertTrue((H[i,a]<=H[i,b]+1.e-6).all())
            self.assertTrue((W[i,a]<=W[i,b]+.020001).all())
            self.assertTrue(m.comfort[a[y==1]].all())
            self.assertEqual((len(d),d.hit_tier.sum(),d.new.sum()),[(8954,112,4),(1133,40,0)][test])
    def test_gate(self):
        self.assertFalse(old.gate_of({10:.01,12:.2,14:.8},12)['block'])
        self.assertTrue(old.gate_of({10:.01,12:.2,14:.8},14)['block'])
        t=pd.read_csv(m.out/'gate_check.csv.gz')
        d=pd.read_csv(m.out/'fresh.csv.gz').merge(t,on=['ds','r','e','f'],validate='1:1')
        self.assertEqual(len(d),1471)
        np.testing.assert_allclose(d.refresh,d.p0,atol=1.e-6)
        self.assertTrue(((d.p0<=d.eps)&d.block_y).sum()==2)
        self.assertTrue((d.block_x==d.block_y).all())
    def test_reaction(self):
        t=pd.read_csv(m.out/'response.csv.gz')
        self.assertEqual(len(t),768*8*4)
        self.assertEqual(t.query('feedback and delay==.7 and policy=="tiered"').hit.sum(),268)
        self.assertTrue((t.groupby(['kind','case','policy']).a.nunique()==1).all())
    def test_queue_and_risk(self):
        import replan as rx
        rng=np.random.default_rng(70)
        n=12
        scheduled=rx.straight(S(speed=rng.uniform(8.,23.,n)))
        for t in rx.revisions:
            motion,road=rx.plans(scheduled,t)
            np.testing.assert_array_equal(motion[:,0],scheduled)
            np.testing.assert_allclose(motion[:,:,:t+rx.delay],np.repeat(scheduled[:,None,:t+rx.delay],21,axis=1))
            self.assertTrue(road[:,0].all())
            self.assertTrue((motion[...,3]>=0).all())
            self.assertTrue((np.abs(np.diff(motion[...,4],axis=2))<=.800001).all())
            rad=np.diff(motion[...,2],axis=2)
            length=np.linalg.norm(np.diff(motion[...,:2],axis=2),axis=-1)
            self.assertTrue((abs(rad)<=.12*length+1e-7).all())
            vals=rng.random((n,21))*.08
            h=rng.random((n,21))*.04
            h[:,0]=0.
            for rule in rx.policies:
                a=rx.choice(vals,h,road,rule)
                self.assertTrue(road[np.arange(n),a].all())
                self.assertTrue((a[vals[:,0]<=.05]==0).all())
                if rule=='guard':self.assertTrue((h[np.arange(n),a]<=.02).all())
            scheduled=motion[np.arange(n),a]
    def test_rolling_pairs(self):
        d=pd.read_csv(m.out/'replan.csv.gz')
        self.assertEqual(len(d),384*6*2)
        a=d[d.policy=='full'].pivot(index=['kind','case'],columns='stage',values='hit')
        self.assertEqual((a.once.sum(),a['update'].sum(),(~a.once&a['update']).sum()),(132,93,0))
        z=d.query('stage=="update"').pivot(index=['kind','case'],columns='policy',values='hit')
        self.assertEqual(((~z.full&z.brake).sum(),(z.full&~z.brake).sum()),(19,17))
        self.assertEqual(z.sum().to_dict(),dict(hold=210,brake=95,single=92,full=93,guard=94,tiered=94))
        self.assertTrue((d.groupby(['kind','case','policy']).a0.nunique()==1).all())
    def test_online(self):
        from triad_query import evaluate
        e=state();o=state(6.,12.,3.,-.3)
        future=np.array(o.position)+np.arange(1,16)[:,None]*.2*np.array(o.velocity)
        pred=(np.broadcast_to(future,(8,15,2)),np.broadcast_to([.6,.15,.5],(8,15,3)),np.ones(9)/9)
        a=evaluate(e,{13:o},{13:pred},sh.box(-50,-50,50,50))
        self.assertEqual(a['ids'],[13])
        self.assertEqual(a['contact'].shape,(2,20,1))
        self.assertTrue((a['introduced'][:,0]==0).all())
        self.assertTrue((a['eliminated']>=0).all())
        self.assertTrue(a['road'][a['action']])
        b=evaluate(e,{13:o},{13:pred},sh.box(1.9,2.9,2.1,3.1))
        self.assertIsNone(b['action'])
        self.assertRaises(ValueError,evaluate,e,{14:o},{13:pred},sh.box(-50,-50,50,50))
if __name__=='__main__':unittest.main()
