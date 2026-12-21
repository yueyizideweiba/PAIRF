"""Inspect Dmax vs the incremental penalty, using the shorter common interval of all six policies."""
from pathlib import Path
import os,gzip,sys,json
import pandas as pd
from scipy.stats import binomtest
B=Path(__file__).resolve().parent
source=B.parent/'public'
sys.path.insert(0,str(source))
from summary25 import near, first
records=source/'records.jsonl.gz'
arch=B/'worst.jsonl.gz'
original={j:v for j,bg,_,v in map(json.loads,gzip.open(records,'rt'))}
assert len(original)==106
partial='--partial' in sys.argv
save='--package' in sys.argv
if partial or save or '--recheck' in sys.argv:
    home=Path(os.environ['HOME25'])
    groups={int(p.stem.split('_')[0]):json.loads(p.read_text()) for p in (home/'results').glob('*_worst_idm.json')}
else:
    groups=dict(map(json.loads,gzip.open(arch,'rt')))
if not partial:assert set(groups)==set(original)
rows=[];changes=[]
for j,u in sorted(groups.items()):
    v=original[j]
    m,d=u['matched'],u['dmax']
    for field in ['scenario','ego','steps','hit','goal','road','events','close','used','comp','changed','delta']:
        assert m[field]==v['matched'][field],(j,field)
    assert {k:o for k,o in m['reuse'].items() if k!='dmax'}==v['matched']['reuse']
    assert m['scenario']==d['scenario'] and m['ego']==d['ego']
    pos=first('matched','dmax',m)
    assert pos==first('matched','dmax',d)
    if pos is None:
        assert 'identical' in d
        for field in ['steps','hit','goal','road','events','close','used','comp']:
            assert m[field]==d[field]
    else:
        assert 'identical' not in d
        i=pos[0]
        c=dict(m['decisions'])[i]
        assert c==dict(d['decisions'])[i]
        for k in ('matched','dmax'):
            z,a,p,P,fall,alarm,h,n,active,gain,M,N,D,cost=c[k]
            changes.append(dict(j=j,scenario=m['scenario'],decision=i,method=k,k=p,ego_change=-fall,original_cost=cost,N=N,P=P,D=D,Dmax=M,
              paired_delta=cost+N+P-fall,dmax_delta=cost+M-fall))
        assert changes[-2]['paired_delta']<=changes[-1]['paired_delta']+1e-8
        assert changes[-1]['dmax_delta']<=changes[-2]['dmax_delta']+1e-8
    t=min(w['steps'] for w in [*v.values(),d])
    for r,q in {**v,'dmax':d}.items():
        gap=sum(near(q,t).values())*.1
        rows.append(dict(j=j,scenario=q['scenario'],method=r,steps=q['steps'],common_t=t,earlier=int(t<min(w['steps'] for w in v.values())),ego=q['hit'],goal=q['goal'],offroad=q['road'],pairs=len(q['events']),events=json.dumps(q['events'],sort_keys=True),near=gap,first_diff=-1 if pos is None else pos[0]))
e=pd.DataFrame(rows)
g=e.groupby('method')
tab=g[['ego','goal','offroad','pairs','near','earlier']].sum()
tab.insert(0,'n',g.size())
print(tab.round(6))
q=e.pivot(index='j',columns='method',values='near')
p=e[e.method=='matched'].set_index('j')
cmp=[]
for r in ('dmax','without','direct','ego','bypass'):
    diff=q.matched-q[r]
    a,b=(diff<-1e-8).sum(),(diff>1e-8).sum()
    c=e[e.method==r].set_index('j')
    cmp.append(dict(contrast=r,lower=a,higher=b,equal=len(q)-a-b,delta_s=diff.sum(),p=binomtest(a,a+b).pvalue if a+b else 1.,changed_events=(p.events!=c.events).sum()))
a=pd.DataFrame(cmp)
print(a.round(6))
q['delta_vs_max']=q.matched-q.dmax
q['diff']=p.first_diff
print(q[q['diff']>=0].to_string())
if not partial:
    if save:
        with gzip.open(arch,'wt') as f:
            for j,u in sorted(groups.items()):f.write(json.dumps([j,u],separators=(',',':'))+'\n')
    for name,t in [('pairs',e),('summary',tab.reset_index()),('first',pd.DataFrame(changes)),('effects',a)]:
        text=t.to_csv(index=False,float_format='%.12g')
        path=B/(name+'.csv')
        if save:path.write_text(text)
        else:assert text==path.read_text(),name
