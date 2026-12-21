"""Map and current geometry of nuPlan from data in archive order."""
from screen import *
s=pd.read_csv('nuplan.csv',dtype={'scenario':str})
n=int(sys.argv[1])
assert len(s)>=n
s=s.iloc[:n].copy()
assert s.is_sdc.all() and s.scenario.is_unique
w=[]
for x in s.itertuples():
    r=screen(x.j)
    assert x.ego==r['ego'] and x.scenario==r['scenario'] and x.sha256==r['sha256']
    raw=orjson.loads(gzip.decompress(opener(x.j).read_bytes()))
    r['log']=x.log;r['tracks']=x.tracks
    r['valid_actors']=sum(o['valid'][0] for o in raw['objects'])
    r['road_max']=max(row.get('id',0) for row in raw['roads'])
    w.append(r)
    if x.j%50==0:print(x.j,flush=True)
a=pd.DataFrame(w)
a['selected']=False;a['random']=a.j<=12016
pool=a[~a.random & (a.valid_actors<=128) & a.kind.isin(('left','cross','chain','loop','merge'))].copy()
pool['responsive']=pool.delta>.1
pool=pool.sort_values(['responsive','dt','j'],ascending=[False,True,True])
seen=set(a.query("random").log);counts={}
for q in pool.itertuples():
    if q.log in seen or counts.get(q.kind,0)>=10:continue
    a.loc[q.Index,'selected']=True
    seen.add(q.log);counts[q.kind]=counts.get(q.kind,0)+1
print(n,a.kind.value_counts(),pool.kind.value_counts(),a.selected.sum(),counts)
a=a.drop(columns=['lanes'])
a.to_csv(B/'nu_pool.csv',index=False)
a.query('selected or random').to_csv(B/'nu_cases.csv',index=False)
