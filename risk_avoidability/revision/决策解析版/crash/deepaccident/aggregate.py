from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import binomtest
from collections import defaultdict
key=['split','uid','eid','wait']
sort=key+['strategy']
if Path('events0.csv').is_file():
    x=pd.concat([pd.read_csv('events%d.csv'%i) for i in range(3)]).sort_values(sort)
    a=pd.concat([pd.read_csv('choices%d.csv'%i) for i in range(3)]).sort_values(key+['index'])
    x.to_csv('replay.csv',index=False);a.to_csv('proposals.csv',index=False)
else:
    x=pd.read_csv('replay.csv');a=pd.read_csv('proposals.csv')
samples=pd.read_csv('roles.csv')
assert len(x)==7*3*len(samples[samples.reason=='included'])
assert not x.duplicated(sort).any()
assert not a.duplicated(key+['index']).any()
assert (x[x.active==1].reason=='available').all()
assert not (x[(x.active==1)&x.execute.isna()].shape[0])
assert (x[(x.active==1)].execute-x[x.active==1].alarm==x[x.active==1].wait).all()
summary=[]
change=[]
for (split,wait),q in x.groupby(['split','wait']):
    ref=q[q.strategy=='record']
    z=q.pivot(index=key,columns='strategy',values=['hit','index','object'])
    for method,t in q.groupby('strategy'):
        report=dict(split=split,wait=wait,strategy=method,roles=len(t),scenarios=t.uid.nunique(),warnings=t.alarm.count(),feasible=(t.reason=='available').sum(),
                active=t.active.sum(),brake=(t.b>0).sum(),steer=(t.lat!=0).sum(),combo=((t.b>0)&(t.lat!=0)).sum(),contact=t.hit.sum(),removed=((z.hit.record>0)&(z.hit[method]==0)).sum(),introduced=((z.hit.record==0)&(z.hit[method]>0)).sum(),replaced=((z.hit.record>0)&(z.hit[method]>0)&(z['object'].record!=z['object'][method])).sum())
        summary.append(report)
        for anchor in ('record','aeb','brake','single','direct','paired'):
            diff=z.hit[anchor]-z.hit[method]
            w=int((diff==1).sum());l=int((diff==-1).sum())
            g=diff.groupby(level='uid').agg(['sum','size'])
            rs=np.random.default_rng(873).integers(len(g),size=(20000,len(g)))
            lo,hi=np.quantile(g['sum'].values[rs].sum(1)/g['size'].values[rs].sum(1),[.025,.975])
            change.append(dict(split=split,wait=wait,reference=anchor,strategy=method,roles=len(t),changed=((z['index'][anchor].clip(lower=0))!=(z['index'][method].clip(lower=0))).sum(),removed=w,introduced=l,net=w-l,pp=100*diff.mean(),low=lo*100,high=hi*100))
summary=pd.DataFrame(summary); summary.to_csv('results.csv',index=False)
pd.DataFrame(change).to_csv('effects.csv',index=False)
print(summary[summary.wait==7].to_string(index=False))
