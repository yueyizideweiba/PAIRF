"""Never pay for a reduction of background risk with a higher predicted ego score."""
import numpy as np
from choice15c import choose15
def rank(F,valid,mid,cost,base,e,h,w,mode,ne=3):
    # All arrays have candidate axis in increasing maneuver cost order.
    # e: state x response x action x pair, h has a single reference action.
    n,m=F.shape;i=np.arange(n)
    N=(w[:,:,None]*e[:,:,:,ne:].max(-1)).sum(1)
    z=np.zeros_like(N)
    _,r=choose15(F,valid,mid,cost,base,N,z,'solo')
    ref=e[i,:,r,:][:,:,None,:]
    if 'local' in mode:h=ref
    if 'res' in mode:
        common=np.minimum(h[:,:,:,ne:],e[:,:,:,ne:])
        N=(w[:,:,None]*common.max(-1)).sum(1)
    d=(e-h).clip(min=0)
    if 'bg' in mode:d=d[:,:,:,ne:]
    inc=d.max(-1)
    ix=np.argsort(-inc,axis=1)
    mass=np.take_along_axis(w[:,:,None],ix,1)
    use=np.minimum(mass,np.maximum(0.,.25-(np.cumsum(mass,axis=1)-mass)))
    P=4*(use*np.take_along_axis(inc,ix,axis=1)).sum(1)
    soft=(valid&mid&(F<=.05)).any(1)
    scope=valid&(~soft[:,None]|mid)
    hard=((e[:,:,:,:ne]>=1.)&(ref[:,:,:,:ne]<1.)).any((1,3))
    ok=scope&~hard&(F<=F[i,r,None])
    if 'abs' in mode:ok&=(e[:,:,:,:ne]<=ref[:,:,:,:ne]+1e-10).all((1,3))
    assert ok[i,r].all()
    if "cover" in mode:
        # retain the response-weighted probability of clearing every pair
        prob=(w[:,:,None]*(e.max(-1)>=1.)).sum(1)
        noP=np.where(ok,F+cost+N,np.inf).argmin(1)
        ok &= prob<=prob[i,noP,None]+1e-10
    if 'plain' in mode:P=z
    if 'only' in mode:N=z
    k=np.where(ok,F+cost+N+P,np.inf).argmin(1)
    if 'solo' in mode:k=r
    assert ok[i,k].all() and (F[i,k]<=F[i,r]).all()
    return k,r,N,P

