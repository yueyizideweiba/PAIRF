from pathlib import Path
import pandas as pd,numpy as np
p=Path(__file__).parent
d=pd.concat([pd.read_csv(p/f'{source}.csv') for source in ('grid','alt','instant_mean')])
assert len(d)==1728 and not d.duplicated(['id','mode']).any() and d['id'].nunique()==216
v=d.groupby('id')[['front','rear','tail','v0','v1','v2','v3']].agg(lambda s:s.max()-s.min()).max()
assert v.max()==0
assert d.contact.eq(d.RT).all() and d.ego.sum()==0
b=d.loc[d['mode']=='mean'].set_index('id')
t=[]
for mode,a in d.groupby('mode'):
    a=a.set_index('id').loc[b.index]
    t.append(dict(mode=mode,n=len(a),RT=a.RT.sum(),ego=a.ego.sum(),fast=a[a.d2==.75].RT.sum(),moderate=a[a.d2==1.].RT.sum(),slow=a[a.d2==1.25].RT.sum(),travel=a.travel.mean(),minEF=a.minEF.mean(),minER=a.minER.mean(),minRT=a.minRT.mean(),cmd_diff_mean=sum(a.commands!=b.commands),cleared_by_mean=sum(a.RT>b.RT),added_by_mean=sum(a.RT<b.RT)))
print(pd.DataFrame(t).round(3).to_string(index=False))
pd.DataFrame(t).to_csv(p/'summary.csv',index=False)
