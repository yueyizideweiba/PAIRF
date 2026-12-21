"""Conditioned risk, evaluated only on predictions (no simulator outcome inputs)."""
import numpy as np
from choice15c import choose15,positive
def rank(F,e,h,w,valid,cost,mild,idx,mode):
    n=len(F);i=np.arange(n)
    valid=valid.copy()
    if e.shape[1]==16 or 'orig' in mode:valid[:,20:]=False
    r=idx[choose15(F[:,idx],valid[:,idx],mild[None,idx],cost[None,idx],np.zeros(n,int),F*0,F*0,'solo')[1]]
    ef=e[i,:,r][:,:,None]
    scope=valid&(~(valid&mild&(F<=.05)).any(1)[:,None]|mild)
    ok=scope&~((e[:,:,:,:3]>=1.)&(ef[:,:,:,:3]<1.)).any((1,3))
    # An ego vehicle can substitute a nonzero steering manoeuvre only if its projected
    # clearance in all branches stays outside the contact buffer or improves.
    shape=(r>=4)[:,None] & (F[i,r,None]<=.05)
    ok &= (F<=np.where(shape,.05,F[i,r,None]))
    ok &= (F[i,r,None]<=.05)|(np.arange(F.shape[1])==r[:,None])
    if 'exact' in mode:ok&=(F<=F[i,r,None])
    if 'buffer' in mode:ok&=~((e[:,:,:,:3]>.40)&(ef[:,:,:,:3]<=.40)).any((1,3))
    if "reserve" in mode:ok&=(r[:,None]>=4)|(np.arange(F.shape[1])<4)
    if 'keep' in mode:ok&=(r[:,None]!=0)|(np.arange(F.shape[1])==0)
    bg=e[:,:,:,3:];bh=h[:,:,:,3:]
    active=np.where(ok[:,None,:,None],bg,-np.inf).max(2)-np.where(ok[:,None,:,None],bg,np.inf).min(2)>1e-9
    N=(w[:,:,None]*(np.minimum(bg,bh)*active[:,:,None]).max(-1)).sum(1)
    d=(bg-bh).clip(min=0)*active[:,:,None]
    P=positive(d,d[:,:,:1]*0,w,'tail')
    if 'mean' in mode:P=(w[:,:,None]*d.max(-1)).sum(1)
    if 'raw' in mode:N=(w[:,:,None]*(bg*active[:,:,None]).max(-1)).sum(1)
    if 'plain' in mode or 'raw' in mode:P=np.zeros_like(P)
    if 'direct' in mode:N=np.zeros_like(N)
    val=F+cost+N+P
    k=idx[np.where(ok,val,np.inf)[:,idx].argmin(1)]
    # No switch without an eligible, modifiable pair
    k=np.where(active.any((1,2)),k,r)
    if 'solo' in mode:k=r
    assert ok[i,k].all() and ok[i,r].all()
    return k,np.column_stack((r,r,F[i,r],F[i,k],N[i,r],N[i,k],P[i,k],P[i,r]))
