"""Post-hoc equal-frequency comparator. Use no outcome information for ranking."""
import pandas as pd, numpy as np
from pathlib import Path
out=Path('revision/paper')
root=out.parent/'results'
ids=['ds','r','e','f']
d=pd.read_csv(root/'dense.csv.gz')
w=pd.read_csv(root/'windows.csv').set_index(ids).sort_index()
def sub(k):return d[d.method==k].set_index(ids).sort_index()
keep=sub('keep');g=sub('selected'); u=sub('unguarded')
w=w.loc[g.index]
assert w.index.is_unique and np.all(g.a==w.a)
A=np.maximum(w[['R0'+str(i) for i in range(4)]].values,w[['R1'+str(i) for i in range(4)]].values)
gain=pd.Series(A[:,0]-A[np.arange(len(A)),u.a],index=u.index)
for keys in [['ds'],['ds','r']]:
    count=(g.a>0).groupby(keys).transform('sum')
    rank=gain.where(u.a>0).groupby(keys).rank(ascending=False,method='first')
    active=rank<=count
    print(keys,active.sum(),(g.a>0).sum())
    print((u.a[active]>0).sum())
    match=u.where(active,keep)
    m=pd.concat([keep,g,u,match],keys=['keep','guard','scene','matched'],names=['rule'])
    m['brake']=m.a>0
    stat=m.groupby(['rule']+keys)[['brake','either','new_actor','saved','induced','early','late']].sum()
    print(stat.groupby('rule').sum().to_string())
    stat.to_csv(out/('matched_'+keys[-1]+'.csv'))
print(pd.crosstab(u.a,g.a))
