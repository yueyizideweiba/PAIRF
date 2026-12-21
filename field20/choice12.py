"""Ego-only selection with a matched, feasible reference. All arrays (state, branch, ego choice, edge)."""
import numpy as np
def select(F, valid, mild, cost, base, edge, prob, variant):
    n,m=F.shape
    i=np.arange(n)
    assert np.all(valid.any(1)) and np.allclose(prob.sum(1),1) and np.isfinite(F).all()
    assert edge.shape[:3]==(n,prob.shape[1],m) and np.min(edge)>=0
    u=np.where(valid,F,np.inf).min(1)
    gentle=(valid&mild&(F<=.05)).any(1)
    scope=valid & (~gentle[:,None]|mild)
    eligible=scope & (F<=np.where(u<=.05,.05,u+.02)[:,None])
    J=F+cost
    r=np.where(eligible,J,np.inf).argmin(1)
    r=np.where(valid[i,base]&(F[i,base]<=.05),base,r)
    diff=edge-edge[i,:,r][:,:,None,:]
    B=(edge.max(3)*prob[:,:,None]).sum(1)
    # New and prevented risk relative to the actually implementable direct decision.
    pos=(diff.max(3).clip(min=0)*prob[:,:,None]).sum(1)
    neg=((-diff.min(3)).clip(min=0)*prob[:,:,None]).sum(1)
    df=F-F[i,r,None]; db=B-B[i,r,None];dj=J-J[i,r,None]
    feasible=scope&(df<=.02)&((F[i,r,None]>.05)|(F<=.05))
    if variant=='solo':feasible[:]=False
    # 'mean' drops the paired increment but retains all raw background scores.
    bias=pos if variant in ('strict','concord') else 0.
    diffcost=dj+db+bias
    ok=feasible&(db<-.02)&(diffcost<-.02)
    # Preserve the direct score in addition to the tier. Branch agreement is checked separately.
    ok &= df <= 1e-8
    if variant=='concord':
        for start in (0,8):
            v=edge[:,start:start+8].max(3)
            w=prob[:,start:start+8]
            ok &= ((v-v[i,:,r][:,:,None])*w[:,:,None]).sum(1)<=1.e-8
    if variant=='cautious' :ok &= pos<.02
    if variant=='flow':
        # Protection of the most affected pair, even if another pair masks it.
        diffcost=dj+2*pos-neg
        ok=feasible&(db<=0)&(2*pos-neg<-.02)&(diffcost<-.02)
    k=np.where(ok.any(1),np.where(ok,diffcost,np.inf).argmin(1),r)
    assert scope[i,k].all()
    return k,r,B,pos,neg
