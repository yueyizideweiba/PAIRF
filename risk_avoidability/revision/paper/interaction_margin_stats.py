"""Statistics from the independently seeded margin replication."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from interaction_stats import out

def summary(write=False):
    q=pd.concat([pd.read_csv(out/f'margin_{k}.csv.gz') for k in ('merge','cross')])
    keys=['kind','case']
    assert len(q)==1024 and not q.duplicated(keys+['policy']).any()
    assert (q.groupby(keys)[list(q.columns[1:q.columns.get_loc('policy')])].nunique()==1).all().all()
    assert q.near.eq(q.min_axis_m<=.50).all() and q.near[q.contact].all()
    assert q.clear_progress.eq(~q.contact&(q.distance>=2.5*q.speed)).all()
    assert q.margin_progress.eq(~q.near&(q.distance>=2.5*q.speed)).all()
    tab=q.groupby('policy')[['near','contact','clear_progress','margin_progress','braked']].sum()
    rows=[]
    rng=np.random.default_rng(7311)
    idx=np.hstack([rng.integers(i,i+128,(5000,128)) for i in [0,128]])
    for metric in ['near','contact','clear_progress','margin_progress']:
        d=q.pivot(index=keys,columns='policy',values=metric)
        for a,b in [('unpaired','hard'),('full','hard'),('unpaired','pad'),('full','pad'),('full','unpaired')]:
            diff=d[a].astype(int)-d[b].astype(int)
            lo,hi=np.percentile(100*diff.values[idx].mean(1),[2.5,97.5])
            plus,minus=(diff==1).sum(),(diff==-1).sum()
            p=binomtest(plus,plus+minus).pvalue if plus+minus else 1.
            rows.append([metric,a,b,minus,plus,diff.mean()*100,lo,hi,p])
    stats=pd.DataFrame(rows,columns='metric policy ref one_to_zero zero_to_one delta_pp lo hi p'.split())
    if write:
        stats.to_csv(out/'margin_paired.csv',index=False)
        tab.to_csv(out/'margin_counts.csv')
    return tab,stats

if __name__=='__main__':
    t,r=summary(True)
    print(t);print(r.round(5).to_string(index=False))
