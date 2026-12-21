"""SMART as the traffic planner on 48 closest first-frame interactions in the new split."""
import json,sys,time,fcntl
from pathlib import Path
import pandas as pd
from summary21pub import records,first_difference,D,out
from analysis5 import dif
def subset():
 return records().sort_values(['distance','j']).head(48).index.tolist()
def run():
 from fast5 import setup
 setup()
 import audit9
 sys.modules['pairs5']=audit9
 import smart5,policy21pub as q
 q.newenv=smart5.newenv
 for j in subset():
    path=Path('results')/f'{j}_smart_traffic.json'
    if path.exists():continue
    with path.with_suffix('.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:continue
        if path.exists():continue
        start=time.monotonic();v={}
        for m in q.policies:
            if m in v:continue
            r=q.trial(j,m,'smart')
            v[m]=r
            if 'hit' not in r:break
            for k,h in r.get('reuse',{}).items():
                if k not in v:v[k]=dict(r,method=k,identical=m,**h)
        v['hybrid']=smart5.trial(j,'hybrid','smart')
        if 'hit' in v['matched']:
            for k in ['hit','road','events','steps','goal','used']:
                assert v['bypass'][k]==v['hybrid'][k],(j,k)
        path.with_suffix('.tmp').write_text(json.dumps(v));path.with_suffix('.tmp').replace(path)
        print(j,round(time.monotonic()-start,2),flush=True)
def summarize(replay):
 import gzip
 path=D/'smarttraffic.jsonl.gz'
 cache={j:v for j,v in map(json.loads,gzip.open(path,'rt'))} if replay else {}
 rows=[];seq=[]
 for j in subset():
    if not replay:cache[j]=json.loads((out/f'results/{j}_smart_traffic.json').read_text())
    v=cache[j]
    if 'hit' not in v['matched']:
        assert 'hit' not in v['hybrid']
        continue
    for k in ['hit','road','events','steps','goal','used']:
        assert v['bypass'][k]==v['hybrid'][k],(j,k)
    for m,z in v.items():
        assert z['scenario']==v['hybrid']['scenario'] and z['j']==j and z['method']==m
        r={k:z[k] for k in ('j','scenario','ego','method','hit','road','goal','used','steps')}
        r.update(bgpairs=len(z['events']))
        if m!='hybrid':
            for k in ('ego','bypass','without'):
                change=first_difference(m,k,z)
                assert change==first_difference(m,k,v[k])
                if change is None:
                    for f in ('hit','road','events','steps','goal','close'):assert z[f]==v[k][f]
                r['diff_'+k]=int(change is not None)
            r.update(dict(zip(('choices','responsive','reducible','anchor_diff'),z['stats'])))
        rows.append(r)
 if not replay:
    with gzip.open(path,'wt') as fp:
        for j,v in cache.items():fp.write(json.dumps([j,v])+'\n')
 a=pd.DataFrame(rows)
 a.to_csv(D/'smarttraffic.csv',index=False)
 print(a.groupby('method')[['hit','road','goal','bgpairs','used','diff_ego','diff_bypass','diff_without','choices','responsive','reducible']].sum(min_count=1).assign(n=a.groupby('method').size()).to_string())
if __name__=='__main__':
 if '--replay' in sys.argv:summarize(True)
 elif '--summary' in sys.argv:summarize(False)
 else:run()
