"""Recount first and subsequent contact pairs. Keep each initial state once per controller."""
from pathlib import Path
import pandas as pd,numpy as np,itertools,gzip,json
from scipy.stats import binomtest
base=Path(__file__).resolve().parent
root=base.parent
data=pd.read_csv(root/'comparison/test_records.csv').fillna('')
rows=[]
def load(f):
    with gzip.open(f) as src:return json.load(src)
def events(q):
    first=q['log'][0]['frame']
    car=set('EXYABC')
    p={}
    for frame,i,j,_ in sorted(q['collisions']):
        if set([i,j])<=car:
            p.setdefault(''.join(sorted([i,j])),frame-first)
    return p
for r in data.itertuples():
    path=(root/'comparison/test' if r.mode in ('basic','behavior','basiceq','behavioreq','full') else root/'carla/tests')/r.scene/(r.mode+'.json.gz')
    z=load(path);p=events(z);ts=min(p.values(),default=1000000)
    assert all(k in r.pairs for k in p)
    before=[k for k,v in p.items() if v==ts];later=[k for k,v in p.items() if v>ts]
    assert not any(len(k)!=2 for k in before+later)
    assert len(before)<=1
    rows.append(dict(scene=r.scene,mode=r.mode,first='|'.join(before),later='|'.join(later),times=' '.join('%s=%.2f'%(k,v/20.)for k,v in p.items()),ego_first=int(any('E' in k for k in before)),peer_first=int(any('E' not in k for k in before)),new_pair=int(bool(later)),peer_later=int(any('E' not in k for k in later)),ego_to_peer=int('E' in ''.join(before) and bool(later) and any('E' not in k for k in later))))
df=pd.DataFrame(rows)
assert (df.ego_first+df.peer_first==data.contact).all()
assert len(df)==288
df.to_csv(base/'chains.csv',index=False)
print(df.groupby('mode').sum(numeric_only=True))
ref=df[df['mode']=='full'].set_index('scene')
tab=[]
for m,q in df.groupby('mode'):
    q=q.set_index('scene').loc[ref.index]
    for k in ('ego_first','peer_first','new_pair','peer_later','ego_to_peer'):
        x=int((q[k]>ref[k]).sum());y=int((q[k]<ref[k]).sum())
        tab.append(dict(method=m,criterion=k,base=int(q[k].sum()),full=int(ref[k].sum()),removed=x,added=y,p=binomtest(x,x+y).pvalue if x+y else 1.))
print(pd.DataFrame(tab).query('method=="basiceq"'))
pd.DataFrame(tab).to_csv(base/'contrasts.csv',index=False)
for f in sorted((base/'paired').glob('*/*.json.gz')):
    a=load(f);b=load(root/'comparison/test'/f.parent.name/f.name)
    assert events(a)==events(b)
    until=min(events(a).values(),default=136)
    for k in ('xyz','v','cmd','steer','lat','info','cause','external'):
        assert [z[k]for z in a['log'][:until]]==[z[k]for z in b['log'][:until]],(f.name,k)
    print(f.parent.name,f.name,events(a),'camera and test identical before impact')
