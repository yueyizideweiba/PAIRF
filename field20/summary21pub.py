"""Summarize paired, closed-loop BehaviorBench evaluation. Does not modify any actions."""
from pathlib import Path
import gzip,hashlib,json,sys,os
import numpy as np,pandas as pd
from scipy.stats import binomtest
from analysis5 import dif
D=Path(__file__).parent/'study/x21pub'
out=Path(os.getenv('PUB21','/dev/shm/pub21'))
def records():
   prev=[row.split() for n in (4,5,9,14,15,17) for row in (D.parents[1]/f'input{n}.txt').read_text().splitlines() if len(row.split())==4 and row.split()[0].isdigit() and len(row.split()[3])==64]
   allrows=[row.split() for k in range(0,1674,128) for row in (D/f'part_{k}.txt').read_text().splitlines()]
   assert len(prev)==7712 and len(allrows)==1674
   for i in [1,2,3]:
     assert len(set(r[i] for r in allrows))==1674
     assert set(r[i] for r in allrows).isdisjoint(r[i] for r in prev)
   source=pd.concat(pd.read_csv(D/f'screen_{i}.csv',dtype={'scenario':str}) for i in range(0,1674,128)).set_index('j')
   assert source.index.to_list()==list(range(7712,9386))
   assert list(source.scenario)==[q[2] for q in allrows]
   assert source.included.sum()==201
   return source.query('included')
def events(row,t):
   return {p for p,i in row['events'].items() if i<=t}
def first_difference(m,k,d):
   seq=[(i,e[m][2],e[k][2]) for i,e in d['decisions'] if e[m][2]!=e[k][2]]
   return seq[0] if seq else None
def calc(j,bg,r,v):
    for k in ('steps','hit','road','goal','events','ego','scenario','used'):
        assert r['hybrid'][k]==v['bypass'][k],(j,bg,k)
    assert len(r)>=7 and len(v)==4
    t=min(q['steps'] for q in v.values())
    h=events(v['bypass'],t)
    a=[]
    for m,q in {**r,**v}.items():
        row={k:q[k] for k in ('j','bg','scenario','ego','method','steps','hit','road','goal','used','comp')}
        row['bgpairs']=len(q['events'])
        row['any']=int(bool(q['events']) or q['hit'])
        if m in v:
            for k in v:
                pos=first_difference(m,k,q)
                assert pos==first_difference(m,k,v[k]),(j,bg,m,k,pos)
                if pos is None:
                    for key in ('hit','road','goal','events','steps','close'):
                        assert q[key]==v[k][key],(j,bg,m,k,key)
                row['diff_'+k]=int(pos is not None)
                row['first_'+k]=int(pos[0]) if pos is not None else -1
            g=events(q,t)
            row.update(dict(zip(('choices','responsive','reducible','anchor_diff'),q['stats'])))
            row.update(common_t=t,common_pairs=len(g),new_pairs=len(g-h),new_event=int(bool(g-h)),lost_pairs=len(h-g),bg_event=int(bool(g)))
        a.append(row)
    return a
def run(partial=False,replay=False):
    src=records()
    rows=[];full=[];skips=[];refs=[];path=D/'records.jsonl.gz'
    loaded={(j,bg):(r,v) for j,bg,r,v in map(json.loads,gzip.open(path,'rt'))} if replay else {}
    for j,record in src.iterrows():
        for bg in ('idm','ppo'):
            if replay:r,v=loaded[j,bg]
            else:
                p=out/'results'/f'{j}_{bg}_reference.json'
                if not p.exists() and partial:continue
                r=json.loads(p.read_text())
                sm=out/'results'/f'{j}_{bg}_smart.json'
                if sm.exists():r.update(json.loads(sm.read_text()))
                elif not partial:raise FileNotFoundError(sm)
                p2=out/'results'/f'{j}_{bg}_test.json'
                if not p2.exists() and partial:continue
                v=json.loads(p2.read_text())
            full.append([j,bg,r,v])
            assert all((u['method'],u['scenario'],u['j'],u['bg'],u['ego'])==(m,record.scenario,j,bg,int(record.ego)) for m,u in {**r,**v}.items())
            if not partial:assert ('hit' in v['matched'])==('hit' in r['smart'])
            if 'hit' not in v['matched']:
                assert 'hit' not in r['hybrid']
                skips.append((j,bg))
                continue
            rows.extend(calc(j,bg,r,v))
    if not partial:
        assert len(full)==402 and sorted(j for j,b in skips if b=='idm')==sorted(j for j,b in skips if b=='ppo')
        if not replay:
            with gzip.open(path,'wt') as fp:
                for rec in full:fp.write(json.dumps(rec)+'\n')
    df=pd.DataFrame(rows)
    print('Skipped',skips)
    g=df.groupby(['bg','method'])
    agg=g[['hit','road','goal','any','bgpairs','new_pairs','new_event','common_pairs','diff_bypass','diff_ego','diff_without','used','choices','responsive','reducible','anchor_diff']].sum(min_count=1)
    agg.insert(0,'n',g.size())
    for key in ['choices','responsive','reducible']:
        agg['n_'+key]=g[key].agg(lambda x:int((x>0).sum()))
    print(agg.round(5).to_string())
    pairs=[];changes=[]
    for bg,b in df.groupby('bg'):
        x=b.query("method=='matched'").set_index('j')
        for m,z in b.groupby('method'):
            y=z.set_index('j')
            if partial and not x.index.equals(y.index):continue
            assert x.index.equals(y.index)
            for c in ['hit','road','goal','any']+(['new_event','bg_event'] if m in ('bypass','without','ego') else []):
                pairs.append([bg,m,c,*dif(y[c],x[c])])
            if m=='without':
                for j in x[x.diff_without>0].index:
                    changes.append([j,bg,x.scenario[j],int(x.first_without[j]),int(y.bgpairs[j]),int(x.bgpairs[j]),int(y.hit[j]),int(x.hit[j]),int(y.goal[j]),int(x.goal[j])])
    pa=pd.DataFrame(pairs,columns='bg comparator event lost gained pp lo hi p'.split())
    ch=pd.DataFrame(changes,columns='j bg scenario proposal_index ref_pairs pairs ref_hit hit ref_goal goal'.split())
    print(ch.to_string(index=False))
    if not partial:
        for n,z,i in [('episodes',df,False),('summary',agg,True),('pairs',pa,False),('switches',ch,False)]:
            z.to_csv(D/(n+'.csv'),index=i)
if __name__=='__main__':run('--partial' in sys.argv,'--replay' in sys.argv)
