"""Restrict P reranking to retain the modeled branches already rescued by the N-only optimum.
Exploratory analysis. Only the simulated predictions are used, never the realized responses.
"""
import numpy as np
import model15c,trial15c,sys
from choice15c import positive,choose15
from report15 import C

def retention(edges,anchor,plain,order,hard=True):
    event=(edges.max(-1)>=1.)
    n,b,k=event.shape
    cleared=(anchor.max(-1)>=1.) & ~event[np.arange(n),:,plain][:,:,None]
    veto=(cleared&event).any(1)
    if not hard:
        veto=(cleared&event).mean(1)>0.05
    return veto[:,order]
def decision(obs,poses,valid,pol,prefix):
    if 'retain' not in pol:return model15c.control15(obs,poses,valid,pol,prefix)
    from model15c import order
    ctx=[]
    def store_edges(e,a,w,m):
        ctx.append((e,a))
        return positive(e,a,w,m)
    def choose(F,v,mid,cost,base,N,P,mode):
        ix=order
        a,r=choose15(F,v,mid,cost,base,N,P,mode+'zero')
        e,h=ctx[0]
        mask=retention(e,h,ix[a],ix)
        out,r2=choose15(F,v,mid,cost,base,N,np.where(mask,1e3,P),mode)
        assert (r2==r).all() and not mask[np.arange(len(a)),out].any()
        return out,r
    model15c.positive=store_edges;model15c.choose15=choose
    try:return model15c.control15(obs,poses,valid,pol,prefix)
    finally:model15c.positive=positive;model15c.choose15=choose15
trial15c.control15=decision
if __name__=='__main__':
    label,k,seed,n=sys.argv[1:]
    trial15c.job(label,k,int(n),int(seed),C+'retain')
