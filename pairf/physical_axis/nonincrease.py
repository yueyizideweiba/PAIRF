"""Sensitivity only. Require no increase in F versus the no-utilization policy on the same feasible set."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'physics'))
from capability import envelopes,choose,COMMAND,ORDER,MILD
from sensitivity import read_scores
def run():
    rows=[]
    for g,s,x in read_scores(D,D.parent/'physics/initial_speed.csv.gz'):
        F=.5*(x['w']+x['wp']);H=.5*(x['h']+x['hp'])
        road=x['road'];d=envelopes(s.speed);i=np.arange(len(s))
        for mu in [.72,.60,.50,.40,.30]:
            ref=choose(F,H,road,d,mu=mu,use_utilization=False)
            old=ref.selected
            new=choose(F,H,road,d,mu=mu)
            # Keep Eq. 9 constraints including the risk of the reference action with the new cost.
            # The old action is feasible in the same grade, but may exceed that newer reference.
            limit=np.minimum(F[i,old],F[i,new.reference])
            mask=new.feasible & ((new.D_c[:,None]>.05)|MILD) & (F<=limit[:,None])
            mask[new.grade==0,1:]=False
            occ=new.utilization
            cost=F+H+.008*(COMMAND+occ**2)
            assert mask.any(1).all()
            strict=ORDER[np.where(mask,cost,np.inf)[:,ORDER].argmin(axis=1)]
            assert (F[i,strict]<=limit).all() and np.array_equal(ref.grade,new.grade)
            for mode,y in [('base',old),('utilization',new.selected),('strict',strict)]:
                changed=old!=y
                small=lambda a:float(a[changed].mean()) if changed.any() else np.nan
                gap=F[i,y]-F[i,old]
                delta=occ[i,y]-occ[i,old]
                before=x['hit'][i,old];after=x['hit'][i,y]
                rows.append(dict(group=g,mu=mu,method=mode,n=len(s),changed=changed.sum(),
                        F_up=(gap>0).sum(),F_down=(gap<0).sum(),delta_F_sum=gap.sum(),delta_F_max=gap.max(),
                        rho_down=(delta<0).sum(),rho_up=(delta>0).sum(),
                        old_rho_on_changed=small(occ[i,old]),new_rho_on_changed=small(occ[i,y]),
                        delta_rho_sum=delta.sum(),hit=after.sum(),new=x['new'][i,y].sum(),hit_removed=(before&~after).sum(),
                        hit_added=(~before&after).sum(),interventions=(y!=0).sum()))
    z=pd.DataFrame(rows)
    z.to_csv(D/'nonincrease.csv',index=False)
    print(z.groupby(['mu','method'])[['changed','F_up','F_down','rho_down','rho_up','delta_rho_sum','hit','new','hit_removed','hit_added']].sum().to_string())
if __name__=='__main__':run()
