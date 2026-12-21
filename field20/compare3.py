from redraw import *
from stable import stabilize,official
from benchmark import replay_grid
def compute(key):
    c=current(key)
    x,z,pts=mesh(c.center,14,.4)
    v,M=inputs(*zip(*[p[:3] for p in c.parts]))
    g=(pts-c.center)@M[0]
    y=replay_grid(c.parts,M[0],g)
    prob=1-(1-quadrature(v[:,:1],g,256)[:,0].clip(0,1)).prod(0)
    tum=official(c.parts,g)
    ij=len(y)//2
    assert y[ij]==c.tab.hit[0]
    for a in [tum,prob]:
        print(key,a[ij],y[ij],a.max(),np.sum((a>.5)&~y.astype(bool)),np.sum((a<=.5)&y.astype(bool)),flush=True)
    np.savez_compressed(m.out/('compare'+str(c.e)+'.npz'),x=x,z=z,score=np.array([y,tum,prob]).reshape(3,len(z),len(x)))
if __name__=='__main__':
    stabilize()
    for key in [X,T]: compute(key)
