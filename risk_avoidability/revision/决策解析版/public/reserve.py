"""Choose fresh Waymo maps from first-frame features and static lanes only."""
import gzip, json
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).parent
w=pd.read_csv(root/'waymo_pool.csv')
m=pd.read_csv(root/'motorway_cases.csv').j
r=pd.read_csv(root/'role_cases.csv').parent
assert w.scenario.is_unique and len(w)==2560
q={s['j']:s for s in map(json.loads,gzip.open(root/'map_evidence.jsonl.gz')) if s['j']>=9386}
# Exclude any map sharing one lane or a nearby origin with prior third-stage trials.
occupied=w.selected | w.j.isin(m) | w.j.isin(r)
lanes={h for j in w.j[occupied] for h in q[j]['lanes']}
xyz=list(w.loc[occupied,['x','y','z']].values)
x=w[w.disjoint & ~occupied & w.kind.notna()].copy()
x['group']=np.select([(x.delta>.1)&((x.crossing+x.opposing+x.converge)>0),
                      x.delta>.1, (x.crossing+x.opposing+x.converge)>0],
                     ['mixed','rear','cross'],'other')
print(len(w),w.disjoint.sum(),occupied.sum(),len(x),x.group.value_counts())
t=[]
for f in x.sort_values(['group','delta','moving','j'], ascending=[True,False,False,True]).itertuples():
 if f.group=='other':continue
 assert f.sha256==q[f.j]['sha256']
 pos=np.array([f.x,f.y,f.z])
 if lanes.intersection(q[f.j]['lanes']) or np.min(np.linalg.norm(np.array(xyz)-pos,axis=1))<=75:continue
 lanes.update(q[f.j]['lanes']);xyz.append(pos);t.append(f.j)
y=x.set_index('j').loc[t].reset_index()
print(y.groupby('group').size())
y.to_csv(root/'reserve.csv',index=False)
y=y.groupby('group',sort=False).head(12)
y.to_csv(root/'test.csv',index=False)
print(y.groupby('group').size(),y.j.tolist())
