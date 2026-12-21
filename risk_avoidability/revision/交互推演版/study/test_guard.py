import numpy as np
from branch_guard import select,peaks
def test_disjoint_peaks_and_ties():
    n,p,d=peaks([[1.,0],[.5,.5]],[[.25,.0],[.5,0.]])
    assert np.allclose(n+p-d,[0,.5])
def test_noncompensation():
    # Two plausible drivers, one affected pair, three ego choices.
    x=np.array([[[1],[0],[.3]],[[0],[.2],[0]]])
    args=(x,[.5,.5],[True]*3,0,[0.]*3)
    assert select(*args,per_response=False).action==1
    assert select(*args).action==2
def test_order_and_constant_scores():
    v=np.ones((5,3,7))*.4
    assert select(v,[.2]*5,[1]*3,1,[0.,1.,2.]).action==1
def test_invariant():
    rng=np.random.default_rng(3947)
    for _ in range(3000):
        x=rng.integers(0,6,(3,6,2))/5
        w=rng.dirichlet([1]*3); ok=rng.random(6)>.4
        r=int(rng.integers(0,6));ok[r]=True
        score=rng.random(6);order=rng.permutation(6)
        ans=select(x,w,ok,r,score,order)
        assert ans.allowed[r] and ok[ans.action]
        assert np.all(x[:,ans.action]<=x[:,r]+1.e-9)
        assert ans.action==r or ans.mean_risk[ans.action]<ans.mean_risk[r]-1.e-9
        n,p,d=peaks(x,x[:,[r],:])
        assert np.all(n+p+1.e-12>=d) and np.all(n+p-d<=np.minimum(n,p)+1.e-12)
if __name__=='__main__':
    for f in (test_disjoint_peaks_and_ties,test_noncompensation,test_order_and_constant_scores,test_invariant):
        f()
        print(f.__name__,'PASS')
