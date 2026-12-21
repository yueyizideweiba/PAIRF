"""Verify one matched-vs-maximum experiment from archived event logs."""
import sys,gzip,json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binomtest
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]/'public'))
from summary25 import near,pairs,first
archive=root/'worst.jsonl.gz'
src=list(map(json.loads,gzip.open(root.parents[1]/'public'/'records.jsonl.gz','rt')))
if len(sys.argv)>1:
    with gzip.open(archive,'wt') as f:
        for j,bg,r,v in src:
            q=json.loads((Path(sys.argv[1])/f'{j}.json').read_text())
            f.write(json.dumps([j,q],separators=(',',':'))+'\n')
data=dict(map(json.loads,gzip.open(archive,'rt')))
assert len(data)==len(src)==106
rows=[]
for j,bg,r,v in src:
    s=data[j]
    m=v['matched']
    replay= 'worst' in s
    assert replay==(m['stats'][1]>0)
    if replay:
        z=s['worst']
        assert z['scenario']==m['scenario'] and z['j']==j
        f=first('matched','worst',z)
        if f is None:
            assert 'matched' in z['reuse']
            for k in ('steps','hit','road','goal','used','events','close','comp'):
                assert m[k]==z[k],(j,k)
    else:
        assert s=={'reuse_all':True}
        z=m;f=None
    t=min(x['steps'] for x in [*v.values(),z])
    h=pairs(m,t);k=pairs(z,t)
    x=sum(near(m,t).values())*.1;y=sum(near(z,t).values())*.1
    rows.append(dict(j=j,scenario=m['scenario'],rerun=int(replay),diverge=-1 if f is None else f[0],matched_steps=m['steps'],worst_steps=z['steps'],common_t=t,
        m_hit=m['hit'],w_hit=z['hit'],m_goal=m['goal'],w_goal=z['goal'],m_road=m['road'],w_road=z['road'],
        m_pairs=len(m['events']),w_pairs=len(z['events']),pairs_removed=len(k-h),pairs_introduced=len(h-k),m_near=x,w_near=y,delta=x-y))
    if j==7177:
        a=next(q for q in s['choices'] if q[0]==14)
        assert a[-2:]==[10,10] and f is None
        rec=[]
        for ix,good in enumerate(a[1]):
            if good:rec.append([ix]+[q[ix] for q in a[2:8]])
        case=pd.DataFrame(rec,columns='proposal W N P D F cost'.split())
        print(case)
        assert (case.N==0).all() and (case.W==case.P).all()
df=pd.DataFrame(rows)
print(df[df.diverge>=0].to_string(index=False));print('n',len(df),'different',sum(df.diverge>=0));print(df.sum(numeric_only=True))
less=(df.delta < -1e-8).sum();more=(df.delta>1e-8).sum()
print(less,more,binomtest(less,less+more).pvalue if less+more else 1.)
for name,d in [('case7177',case),('paired',df)]:
    t=d.to_csv(index=False,float_format='%.12g');p=root/(name+'.csv')
    if len(sys.argv)>1:p.write_text(t)
    else:assert t==p.read_text()
