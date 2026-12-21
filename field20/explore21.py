import action21 as base
from action21 import *
def select(F,e,h,w,valid,pol):
    mode=pol.removeprefix('renew17')
    n=len(F);i=np.arange(n)
    valid=valid.copy()
    if e.shape[1]==16 or 'orig' in mode:valid[:,20:]=False
    r=idx[choose15(F[:,idx],valid[:,idx],mild[None,idx],cost[None,idx],np.zeros(n,int),F*0,F*0,'solo')[1]]
    ef=e[i,:,r][:,:,None]
    scope=valid&(~(valid&mild&(F<=.05)).any(1)[:,None]|mild)
    ok=scope&~((e[:,:,:,:3]>=1.)&(ef[:,:,:,:3]<1.)).any((1,3))
    # Keep risk of contact in each response, match risk budget; allow small changes in clearance
    hard=e[:,:,:,:3];anchor=ef[:,:,:,:3]
    if 'margin' in mode:ok&=~((hard>.40)&(anchor<=.40)).any((1,3))
    if 'exact' in mode:ok&=F<=F[i,r,None]
    elif 'band' in mode:ok&=F<=np.where(F[i,r,None]<=.05,.05,F[i,r,None])
    else:ok&=F<=np.where(F[i,r,None]<=.05,.05,F[i,r,None]+.02)
    # Ignore completely immutable pairs, and evaluate increment only on neighbor pairs
    bg=e[:,:,:,3:];bh=h[:,:,:,3:]
    active=np.where(ok[:,None,:,None],bg,-np.inf).max(2)-np.where(ok[:,None,:,None],bg,np.inf).min(2)>1e-9
    N=(w[:,:,None]*(np.minimum(bg,bh)*active[:,:,None]).max(-1)).sum(1)
    d=(bg-bh).clip(min=0)*active[:,:,None]
    P=(w[:,:,None]*d.max(-1)).sum(1)
    if 'tail' in mode:P=positive(d,d[:,:,:1]*0,w,'tail')
    if 'raw' in mode:N=(w[:,:,None]*(bg*active[:,:,None]).max(-1)).sum(1)
    if 'plain' in mode or 'raw' in mode:P=np.zeros_like(P)
    if 'direct' in mode:N=np.zeros_like(N)
    if 'strict' in mode:ok&=(F[i,r,None]<=.05)|(np.arange(F.shape[1])==r[:,None])
    val=F+cost+N+P
    k=idx[np.where(ok,val,np.inf)[:,idx].argmin(1)]
    if 'solo' in mode:k=r
    assert ok[i,k].all() and ok[i,r].all()
    return k,np.column_stack((r,r,F[i,r],F[i,k],N[i,r],N[i,k],P[i,k],P[i,r]))
base.select=select
if __name__=='__main__':
    for j,k in enumerate(['restart','resume','aware','cross','occluded']):
        if j%int(sys.argv[2])==int(sys.argv[1]):run('pilot',k,1931119+j*6,1152,sys.argv[3:])
