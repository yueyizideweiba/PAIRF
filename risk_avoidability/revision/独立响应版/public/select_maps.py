"""Reserve static roads by an exact geometry and origin separation rule before planning."""
from screen import *
import glob
def load(pattern):
 return pd.DataFrame(orjson.loads(l) for f in sorted(glob.glob(pattern)) for l in open(f,'rb')).sort_values('j')
g=load('geom*.jsonl');s=load('screen*.jsonl')
assert len(s)==2560 and len(g)==6794
assert set(s.scenario)<=set(g.scenario)
assert (s.j.to_numpy()-2560==g.iloc[-len(s):].j.to_numpy()).all()
assert (s.sha256.to_numpy()==g.iloc[-len(s):].sha256.to_numpy()).all()
old=set(pd.read_csv(B/'previous.csv',dtype=str).scenario)
previous=g[(g.j<5152)|g.scenario.isin(old)|g.scenario.isin(s.query('j<=9417').scenario)]
u={v for q in previous.lanes for v in q};seen=s.scenario.isin(old)
s['overlap']=s.lanes.apply(lambda l:len(u.intersection(l)))
s['near']=cKDTree(previous[['x','y','z']]).query(s[['x','y','z']])[0]
s['past']=seen;s['random']=s.j<=9417
s['disjoint']=(s.overlap==0)&(s.near>75)&~seen&~s.random&(s.lanes.apply(len)>0)
f=s[s.disjoint & s.kind.isin(('loop','left','cross','merge','chain'))].copy()
f['responsive']=(f.delta>.1)
f=f.sort_values(['responsive','dt','j'],ascending=[False,True,True])
selected=[];taken=set();points=[];counts={}
for q in f.itertuples():
 if counts.get(q.kind,0)>=12:continue
 if taken.intersection(q.lanes):continue
 p=np.array([q.x,q.y,q.z])
 if any(np.linalg.norm(p-a)<75 for a in points):continue
 selected.append(q.j);taken.update(q.lanes);points.append(p);counts[q.kind]=counts.get(q.kind,0)+1
s['selected']=s.j.isin(selected)
s.drop(columns='lanes').to_csv(B/'waymo_pool.csv',index=False)
s.query('selected').drop(columns='lanes').to_csv(B/'waymo_cases.csv',index=False)
print('previous',len(previous),'seen',sum(seen),'random_old',sum(seen&s.random),'unseen',sum(~seen&~s.random),'disjoint',sum(s.disjoint),'eligible',sum(s.disjoint&s.kind.notna()))
print(f.kind.value_counts(),counts)
print(s.query('selected').groupby('kind').delta.agg(['count','median',lambda s:(s>.1).sum()]))
with gzip.open(B/'map_evidence.jsonl.gz','wb') as f:
 for r in pd.concat((g,s))[['j','scenario','lanes','x','y','z','sha256']].to_dict('records'):
    f.write(orjson.dumps(r)+b'\n')
