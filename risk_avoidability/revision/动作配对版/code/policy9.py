"""The common policy has no interface to the controls of surrounding vehicles."""
import numpy as np
def choose(F,H,G,P,A,Q,extra,valid,mild,cost,ref,variant):
    """Rows are current ego states. Columns are ego options.
    F, H: ego risk and paired positive increments.
    G,P and A,Q: risks and increments among neighbors for two response models.
    """
    n=len(F); i=np.arange(n)
    assert all(x.shape==F.shape for x in (H,G,P,A,Q,extra,valid,mild,cost))
    assert valid.any(1).all()
    if variant in ('removed','excess'):H,P,Q=H*0,P*0,Q*0
    if variant in ('removed','contact'):extra=extra*0
    if 'noother' in variant:P,Q=P*0,Q*0
    if 'noego' in variant:H=H*0
    if 'passive' in variant:A,Q=G,P
    guarded=variant in ('limited','paired9','ego9','consensus','plus9')
    if guarded:
        # Fix primary cost and reserve positive contact increments for the second stage.
        extra=extra*0
        H=H*0
    best=np.where(valid,F,np.inf).min(1)
    cap=np.where(best<=.05,.05,best+.02)
    comfort=(valid & mild & (F<=.05)).any(1)
    allowed=valid & (~comfort[:,None] | mild) & (F<=cap[:,None])
    obj=F+H+.10*extra+cost
    r=np.where(allowed,obj,np.inf).argmin(1)
    r=np.where(valid[i,ref]&(F[i,ref]<=.05),ref,r)
    # Penalize new risk relative to the same behavior and reference maneuver.
    # Discount a benefit that disappears if a following driver yields independently.
    u=F[i,r,None]
    feasible=valid & (~comfort[:,None] | mild) & (F<=np.where(u<=.05,np.minimum(.05,u+.02),u+.02))
    B=.7*G+.3*A
    new=np.maximum(P,Q)
    aux=B+new if not guarded or variant=="plus9" else B
    D=aux-aux[i,r,None]
    change=obj-obj[i,r,None]
    ok=feasible & (D<-.02)&(D+change<-.02)
    if guarded:
        # Same reference maneuver, time and hypothesis within every pair.
        delta=new-new[i,r,None]
        g=G-G[i,r,None]; a=A-A[i,r,None]
        if variant=='limited':ok &= (delta<-.005)
        if variant=='paired9':ok &= (delta<=1e-8)&(a<=.02)&(g<=.02)
        if variant=='consensus':ok &= (a<=.02)&(g<=.02)
        if variant=='ego9':ok[:]=False
    if 'direct' in variant:ok[:]=False
    chosen=np.where(ok.any(1),np.where(ok,D+change,np.inf).argmin(1),r)
    assert feasible[i,chosen].all()
    return chosen,r
