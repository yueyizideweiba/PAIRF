"""Independent checks for the two adapted literature readouts and matched ranking."""
import unittest
from types import SimpleNamespace as NS
import shutil
import numpy as np
import torch
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score, average_precision_score
from experiments.solver.comparison import scores, centers
from experiments.solver.path_contact import inputs, ref
from revision.paper.comparison_stats import ranks


def case(x=3.,z=2.,cov=(1.,0.,.6)):
    car = lambda p: NS(position=p,yaw=0.,velocity=(0.,0.),dimensions=(2.,1.5,4.))
    target = car((x,z))
    xy = np.broadcast_to(target.position,(8,15,2)).copy()
    cv = np.broadcast_to(cov,(8,15,3)).copy()
    return [car((0.,0.))],[target],[(xy,cv,np.eye(9)[0])]


class ComparisonTests(unittest.TestCase):
    def test_ru_decay_and_translation(self):
        args=case()
        for key,t in [('ru',.04),('ru5',.2)]:
            v=scores(*args,key,[(0,0),(2,3)],device='cpu')
            np.testing.assert_allclose(v[0,0],np.exp(-.1*t)*np.array([np.exp(-13/18),1]))
            np.testing.assert_allclose(v,np.broadcast_to(v[:,:1],v.shape))

    def test_modes_before_time_peak(self):
        es,os,pr=case(8,0)
        xy,cv,p=pr[0]
        xy[0,1,:]=0
        xy[1,2,:]=0
        p[:2]=[.4,.6]
        ss=scores(es,os,pr,'ru5',device='cpu')
        self.assertAlmostEqual(ss[0,0,0],(.6+.4*np.exp(-64/18))*np.exp(-.06))

    def test_conditional_against_normal_cdf(self):
        # Stationary neighbor, covariance interpolated from zero during first 0.2 s.
        u,w=np.polynomial.legendre.leggauss(24)
        sd=np.minimum(1,1.5*(u+1)/.2)
        free=np.ones_like(sd)
        for x,z in [(3,2),(4,4),(4,0),(2,4),(2,0)]:
            a=ndtr((1-x)/sd)-ndtr((-1-x)/sd)
            b=ndtr((2-z)/sd)-ndtr((-2-z)/sd)
            free*=1-a*b
        truth=-np.expm1(-1.5*w@((1-free)/free))
        self.assertAlmostEqual(scores(*case(cov=(1.,0.,1.)),'conditional',device='cpu')[0,0,0],truth,places=9)

    def test_correlated_mixture(self):
        args=case(cov=(1.,.45,.8))
        args[2][0][0][1,:,0]+=1
        args[2][0][2][:2]=[.5,.5]
        def q(method):
            return scores(*args,method,order=96,time_order=10,device='cpu')
        np.testing.assert_allclose(q('fixed'),q('conditional'),atol=2e-7)

    def test_detect_narrow_density(self):
        args=case(0,0,(1e-6,0.,1e-6))
        self.assertAlmostEqual(scores(*args,'conditional',device='cpu')[0,0,0],1.,places=8)
        self.assertLess(scores(*args,'fixed',device='cpu')[0,0,0],.01)

    def test_deterministic_ablation(self):
        args=case(1.,0.)
        s,_=inputs(*args)
        s[..., [2,3,6,15]]=0.
        np.testing.assert_allclose(centers(s),ref(s)[1][...,-1])

    @unittest.skipUnless(torch.cuda.is_available() and shutil.which('nvcc'),'no CUDA compiler')
    def test_cpu_cuda(self):
        args=case(cov=(1.,-.5,.7))
        for k in ('conditional','fixed','ru','ru5'):
            def run(device):
                return scores(*args,k,[(0.,0.),(1.,1.)],device=device)
            np.testing.assert_allclose(run('cpu'),run('cuda'),atol=1e-10)

    def test_cluster_tied_scores(self):
        y=np.array([1,0,1,1,0,0])
        s=np.array([.2,.2,.4,.8,.4,.1])
        g=np.array([0,0,0,1,1,2])
        weights=np.array([[2,1,0],[0,1,1],[1,1,1]])
        refvals=[[f(y,s,sample_weight=w[g]) for f in (average_precision_score,roc_auc_score)] for w in weights]
        np.testing.assert_allclose(ranks(y,s,g,weights),refvals)

    def test_invalid_grid(self):
        for g in ([],[[0,0,0]],[[0,np.nan]]):
            with self.assertRaises(ValueError):
                scores(*case(),'ru',grid=g)

if __name__=='__main__':
    unittest.main()
