"""Post-hoc execution guard. Veto a changed lateral target, no score recomputation.
Unchanged decisions replicate the entire logged trajectory by induction."""
from pathlib import Path
import sys,os,json,gzip,inspect
import numpy as np,pandas as pd
B=Path(__file__).resolve().parent
methods=('matched','without','direct')
off=np.array([-1,0,1]*5+[-.5,0,.5])
def different(q,m):
    return next((v[m][15] for _,v in q['decisions'] if off[v[m][1]]!=off[v[m][2]]),None)
def simulate(slot,n):
    from fast5 import setup
    setup()
    import audit9
    sys.modules['pairs5']=audit9
    import local27 as q
    src=inspect.getsource(q.select27)
    before=' result={m:[z,a,k,float(P[k])'
    assert src.count(before)==1
    src=src.replace(before,''' # Revert to r if changing the lateral target. Same eligibility, loss and risk.
 b,c,d=[a if self._off_array[k]!=self._off_array[a] else k for k in (b,c,d)]
'''+before)
    scope={**vars(q)}
    exec(src,scope);q.select27=scope['select27']
    for bg in ('ppo','idm'):
        for k,path in enumerate(sorted(Path('results').glob(f'*_pair_{bg}.json'))):
            if k%n!=slot: continue
            batch=json.loads(path.read_text())
            targets=[m for m in methods if different(batch[m],m) is not None]
            if not targets:continue
            j=batch['matched']['j']
            dest=Path(f'results/{j}_guard_{bg}.json')
            if dest.exists():continue
            out={}
            for m in targets:
                if m in out:continue
                z=q.trial(j,m,bg)
                out[m]=z
                for o,h in z['reuse'].items():
                    if o in targets and o not in out:out[o]=dict(z,method=o,identical=m,**h)
            assert set(out)==set(targets)
            dest.write_text(json.dumps(out));print(j,bg,targets,flush=True)
def summarize(replay):
    from summary27 import relief,margins,first
    src=B/'guards.jsonl.gz'
    if replay:saved={(j,bg):v for j,bg,v in map(json.loads,gzip.open(src,'rt'))}
    else:saved={}
    effects=[];rows=[];lines=[]
    for bg,f in [('idm','records.jsonl.gz'),('ppo','ppo_records.jsonl.gz')]:
        for j,g,_,v in map(json.loads,gzip.open(B/f,'rt')):
            assert g==bg
            targets=[m for m in methods if different(v[m],m) is not None]
            z={}
            if targets:
                z=saved[j,bg] if replay else json.loads(Path(f'results/{j}_guard_{bg}.json').read_text())
                assert set(z)==set(targets)
                lines.append([j,bg,z])
            u={m:z.get(m,v[m]) for m in (*methods,'ego','bypass')}
            t=min(q['steps'] for q in [*u.values(),*v.values()])
            def pairs(q):return {p for p,i in q['events'].items() if i<=t}
            for m,q in u.items():
                if m in methods:
                    assert different(q,m) is None
                near=sum(margins(q,t).values())*.1
                rows.append(dict(bg=bg,j=j,scenario=q['scenario'],method=m,hit=q['hit'],offroad=q['road'],goal=q['goal'],
                    pairs=len(q['events']),near_s=near,t=t,changed=int(m in targets),veto_at=different(v[m],m) if m in targets else -1))
                if m=='matched':continue
                r=u['matched']
                # Unchanged trajectories reuse original ledger, so apply the veto to the
                # other alternatives when looking for their first true divergence.
                def choose(a,m):
                    return a[m][1] if m in methods and off[a[m][2]]!=off[a[m][1]] else a[m][2]
                def fork(d):
                    return next((o[m][15] for _,o in d['decisions'] if choose(o,m)!=choose(o,'matched')),-1)
                assert fork(q)==fork(r),(bg,j,m)
                if fork(q)<0:
                    for col in ('events','close','goal','steps','hit','comp','road'):assert q[col]==r[col]
                effects.append(dict(j=j,bg=bg,compare=m,first=fork(q),added=len(pairs(r)-pairs(q)),removed=len(pairs(q)-pairs(r)),delta_s=.1*sum(margins(r,t).values())-near))
    if not replay:
        with gzip.open(src,'wt') as f:
            for z in lines:f.write(json.dumps(z,separators=(',',':'))+'\n')
    df=pd.DataFrame(rows);ef=pd.DataFrame(effects)
    for (bg,j),r in df.groupby(['bg','j']):
        for column in ('hit','offroad','goal'):
            assert r[r.method!='bypass'][column].nunique()==1,(bg,j,column)
    avg=df.groupby(['bg','method'])[['hit','offroad','goal','pairs','near_s','changed']].sum().reset_index()
    a=[]
    for (bg,m),s in ef.groupby(['bg','compare']):
        a.append(dict(bg=bg,compare=m,switched=(s['first']>=0).sum(),added=s.added.sum(),removed=s.removed.sum(),**relief(s.delta_s)))
    b=pd.DataFrame(a)
    for k,u in [('episodes',df),('changes',ef),('summary',avg),('contrasts',b)]:
        path=B/f'guard_{k}.csv';text=u.to_csv(index=False,float_format='%.12g')
        if replay:assert text==path.read_text()
        else:path.write_text(text)
    print(avg.to_string(index=False));print(b.to_string(index=False))
if __name__=='__main__':
    if '--simulate' in sys.argv:simulate(*map(int,sys.argv[2:]))
    else:summarize('--replay' in sys.argv)
