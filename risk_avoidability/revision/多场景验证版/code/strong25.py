"""Fair controls for paired decomposition vs tail risk on the same proposals."""
import study25 as s
from pathlib import Path
import sys
import numpy as np
s.suites['factor']=[(k,seed,n,False) for tag,k,seed,n in s.verify]
s.suites['independent']=[(k,9042157+367*j,1152,True) for j,k in enumerate(s.BASE+s.SHIFT+s.NEW)]
base=s.reselect
def rank(F,e,h,w,*args,mode,**kwargs):
    if variant.endswith('tailraw'):
        h=np.zeros_like(h)  # N=0, X is the undivided branch maximum
        mode='tail'
    elif variant.endswith('mean'):
        mode='mean'
    elif variant.endswith('differential'):
        # Compare the candidate to matched continuation in the upper tail.
        # Subtracting the expected overlap avoids a second contribution by invariant risk.
        z=base(F,e,h,w,*args,mode='tail',**kwargs)
        bg=e[:,:,:,3:];old=h[:,:,:,3:]
        ok=z.eligible
        upper=np.where(ok[:,None,:,None],bg,-np.inf).max(2)
        lower=np.where(ok[:,None,:,None],bg,np.inf).min(2)
        active=(upper-lower>1.e-9)[:,:,None,:]
        # Tail of signed *scene* changes, which trades reductions vs increases
        # only across matched response branches.
        diff=(bg*active).max(-1)-(old*active).max(-1)
        from experiments.solver.pairf_reselection import upper_quarter
        Q=upper_quarter(diff,w)
        k=s.idx[np.where(ok,F+s.cost+Q,np.inf)[:,s.idx].argmin(1)]
        k=np.where(active.any((1,2,3)),k,z.ego)
        return type(z)(z.ego,k,ok,z.common,Q)
    return base(F,e,h,w,*args,mode=mode,**kwargs)
s.reselect=rank
old=s.policy
def policy(*args):
    global variant
    variant=args[-1]
    return old(*args)
s.policy=policy
if __name__=='__main__':
    tag,part,parts=sys.argv[1:4]
    for entry in s.suites[tag][int(part)::int(parts)]:
        lead='adapt' if entry[-1] else 'all'
        modes=['hold','ref',lead,lead+'drop',lead+'raw',lead+'mean',lead+'tailraw',lead+'differential']
        s.run(tag,*entry,modes)
