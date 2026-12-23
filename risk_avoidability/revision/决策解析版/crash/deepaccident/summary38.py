"""Rebuild matched results from the released per-role events, without maps, network or source logs."""
from pathlib import Path
import numpy as np,pandas as pd
rows=[]
for prefix in (Path('.'),Path('third')):
 x=pd.read_csv(prefix/'direction.csv')
 a=pd.read_csv(prefix/'direction_choices.csv')
 prefixkeys=['split','uid','eid','wait']
 recorded=x[x.strategy=='record']
 assert len(x)==7*len(recorded) and not x.duplicated(prefixkeys+['strategy']).any()
 driven=x[x.active==1].merge(a,on=prefixkeys+['index'],suffixes=('','_proposal'),validate='many_to_one')
 assert len(driven)==int(x.active.sum()) and driven.direction.eq(1).all()
 assert driven.hit.eq(driven.hit_proposal).all()
 known=pd.read_csv(prefix/'direction_results.csv')
 for (split,w),d in x.groupby(['split','wait']):
    z=d.pivot(index=['uid','eid'],columns='strategy',values=['hit','index'])
    for target in ['record','aeb','brake','single','direct','paired','protected']:
        k=known[(known.wait==w)&(known.split==split)&(known.strategy==target)].iloc[0]
        assert k.contact==int(z.hit[target].sum())
        assert k.added==int(((z.hit[target]==1)&(z.hit.record==0)).sum())
        assert k.removed==int(((z.hit[target]==0)&(z.hit.record==1)).sum())
    for ref in ['record','aeb','brake','single','direct','paired']:
        delta=z.hit[ref]-z.hit.protected
        g=delta.groupby(level='uid').agg(['sum','size'])
        ids=np.random.default_rng(38).integers(0,len(g),size=(20000,len(g)))
        dist=g['sum'].values[ids].sum(1)/g['size'].values[ids].sum(1)
        lo,hi=np.quantile(dist,[.025,.975])
        rows.append(dict(split=split,wait=w,ref=ref,against='protected',roles=len(z),scenes=len(g),removed=(delta==1).sum(),introduced=(delta==-1).sum(),net=delta.sum(),pp=100*delta.mean(),low=100*lo,high=100*hi))
y=pd.DataFrame(rows)
y.to_csv('paired38.csv',index=False)
print(y.query("wait==7 and ref in ['record','direct','aeb']").round(2).to_string(index=False))
