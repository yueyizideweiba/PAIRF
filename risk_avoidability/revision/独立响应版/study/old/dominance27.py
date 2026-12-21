"""Do not compensate an increase for one driver response with relief for
a different response. Compare to the feasible nominal action, not coasting."""
import sys,numpy as np
import corridor27 as corridor
from aligned27 import KINDS
orig=corridor.b.metrics
def comparisons(u,h,w,ok,r):
    m=orig(u,h,w,ok,r)
    x=u[:,:,:,3:]
    reference=x[np.arange(len(r)),:,r][:,:,None,:]
    # All gates contain r. Keep the same score, h and index set for the
    # unrestricted calculation. Vary only admissibility at the last step.
    m['weakgate']=~((x==1.)&(reference<1.)).any((1,3))
    m['strictgate']=~(x>reference+1.e-9).any((1,3))
    # Comparable gate on the maximum risk, without preserving pair or branch.
    m['meangate']=m['direct']<=np.take_along_axis(m['direct'],r[:,None],axis=1)+1.e-9
    return m
rank0=corridor.b.rank
def admissible(m,fe,ok,r,key):
    gate=dict(pair='strictgate',raw='weakgate',worst='meangate',diff='strictgate',soft='weakgate')
    if key not in gate:return rank0(m,fe,ok,r,key)
    mask=ok&m[gate[key]]
    assert mask[np.arange(len(mask)),r].all()
    proposal=rank0(m,fe,mask,r,'tail' if key in ('diff','soft') else 'direct')
    # Require a strict change in predicted neighbour risk before re-selection.
    # Don't reselect only to optimise F+c in a newly reduced set.
    idx=np.arange(len(r))
    return np.where(m['direct'][idx,proposal]<m['direct'][idx,r]-1e-9,proposal,r)
if __name__=='__main__':
    corridor.b.metrics=comparisons
    corridor.b.rank=admissible
    corridor.activate()
    tag,part,parts,n,seed,*modes=sys.argv[1:]
    for j,k in enumerate(KINDS[:8]):
        if j%int(parts)==int(part):
            corridor.b.s.run(tag,k,int(seed)+761*j,int(n),True,modes)
