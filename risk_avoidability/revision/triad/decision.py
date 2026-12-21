"""Tier-preserving PAIRF. Input rows must contain all 20 actions in maneuver.B/L order."""
import numpy as np
from maneuver import classify, comfort, B, L, order

def select(w,h,road,*,budget=.05,gamma=.02,eta=.02):
    """Select actions using only forecast scores and road geometry.
    Returns -1 for both phase and action when the reference does not
    satisfy the road check. It must not be used as an array index.
    """
    w,h=np.asarray(w,float),np.asarray(h,float)
    road=np.asarray(road)
    if (w.ndim!=2 or w.shape[1]!=len(B) or road.shape!=w.shape or
            h.shape!=w.shape or road.dtype!=np.bool_):
        raise ValueError('Expected matching (n,20) arrays and a Boolean road mask')
    if (not 0<=budget<=1 or not 0<=gamma<=1 or not np.isfinite(eta) or eta<0 or
        not np.all((w>=0)&(w<=1)&(h>=0)&(h<=1)) or np.any(h[:,0]!=0)):
        raise ValueError('Invalid score, budget or paired hold transition')
    idx=np.flatnonzero(road[:,0])
    ref=np.full(len(w),-1,dtype=int); a=ref.copy();phase=ref.copy()
    if len(idx):
        w,h,valid=w[idx],h[idx],road[idx]
        wc,we,stage,current=classify(w,valid,limit=budget)
        phase[idx]=stage;ref[idx]=current
        j=np.arange(len(idx))
        allowed=valid & ((wc[:,None]>budget)|comfort)
        cap=w[j,current]+eta
        cap[stage!=3]=np.minimum(cap[stage!=3],budget)
        pool=allowed & (w<=cap[:,None])
        least=np.min(np.where(pool,h,np.inf),axis=1)
        choice=order[np.where(pool & (h==least[:,None]),w,np.inf)[:,order].argmin(1)]
        a[idx]=np.where(h[j,current]>gamma,choice,current)
        assert pool[j,a[idx]].all() and np.all(h[j,a[idx]]<=h[j,current])
    return phase,ref,a
