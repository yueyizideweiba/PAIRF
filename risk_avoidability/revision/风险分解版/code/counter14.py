"""Reference-anchored incremental risk. E first, other pairs last. No scenario metadata."""
import numpy as np
def select(F, valid, mild, cost, base, edge, prob, variant, direct=3, cap=.02, eps=.05, lam=1., proximity=None):
    n,m=F.shape
    i=np.arange(n)
    assert np.all(valid.any(1)) and np.allclose(prob.sum(1),1) and np.isfinite(F).all()
    assert edge.shape[:3]==(n,prob.shape[1],m) and np.min(edge)>=0
    u=np.where(valid,F,np.inf).min(1)
    gentle=(valid&mild&(F<=eps)).any(1)
    scope=valid & (~gentle[:,None]|mild)
    eligible=scope & (F<=np.where(u<=eps,eps,u+cap)[:,None])
    J=F+cost
    r=np.where(eligible,J,np.inf).argmin(1)
    r=np.where(valid[i,base]&(F[i,base]<=eps),base,r)
    anchor=np.where(valid[i,base],base,r)
    if variant=='rbase':anchor=r
    extra=proximity;proximity=edge
    diff=proximity-proximity[i,:,anchor][:,:,None,:]
    B=(edge[:,:,:,direct:].max(3)*prob[:,:,None]).sum(1)
    if variant in ("bgonly","back"):diff=diff[:,:,:,direct:]
    pos=(diff.max(3).clip(min=0)*prob[:,:,None]).sum(1)
    if variant=='resid':
        # Positive part already charged inside the maximal direct/background risk, per hypothesis.
        masks=[]
        for part in (edge[:,:,:,:direct],edge[:,:,:,direct:]):
            delta=part-part[i,:,anchor][:,:,None,:]
            peak=part.max(-1)
            growth=(peak-peak[i,:,anchor][:,:,None]).clip(min=0)
            masks.append((delta.max(-1).clip(min=0)-growth).clip(min=0))
        pos=(np.maximum(*masks)*prob[:,:,None]).sum(1)
    neg=((-diff.min(3)).clip(min=0)*prob[:,:,None]).sum(1)
    feasible=scope & (F<=F[i,r,None]+cap) & ((F[i,r,None]>eps)|(F<=eps))
    # Require non-increase of the unpenalized total relative to the ego-only decision.
    total=J+B
    feasible &= total<=total[i,r,None]+1e-10
    if variant=='nop':lam=0.
    if variant=='solo14':feasible &= np.arange(m)==r[:,None]
    if variant=='guard14':
        # All else equal, protect branches that would stay contact-free under continuation.
        # P alone cannot compensate an arbitrarily small weight in the average cost.
        # Never allow higher probability of breaking an initially clear branch than the ego-only reference.
        clear=(edge[i,:,anchor].max(-1)<1.)
        induced=((edge.max(-1)>=1.)*clear[:,:,None]*prob[:,:,None]).sum(1)
        feasible &= induced<=induced[i,r,None]+1e-10
    if variant=='stress14':
        proximity=extra
        # Test whether the proposed change introduces a new contact under the alternative response.
        # A tie does not veto, and the ego reference always passes.
        new=(proximity[:,:,:,direct:]>=1.) & (proximity[i,:,r][:,:,None,direct:]<1.)
        feasible &= ~((new.any(-1)&(prob[:,:,None]>0)).any(1))
    score=total+lam*pos
    k=np.where(feasible,score,np.inf).argmin(1)
    assert feasible[i,k].all()
    return k,r,B,pos,neg

