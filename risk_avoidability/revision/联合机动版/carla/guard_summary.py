"""Per-policy intervention, leading contact and full trajectory checks for cross traffic."""
from pathlib import Path
import numpy as np
import pandas as pd
import gzip,json,sys
from scipy.stats import binomtest
from check import footprint
import shapely

def read(path):
    z=json.load(gzip.open(path))
    log=z['log']; states=np.array([t['xyz'] for t in log]); t0=log[0]['frame']
    assert len(log)==136 and states.shape==(136,6,8)
    vehicle=footprint(states,z['boxes'])
    gap=min(shapely.distance(vehicle[:,0],vehicle[:,j]).min() for j in range(1,6))
    events=sorted(set((e[0]-t0,''.join(sorted(e[1:3]))) for e in z['collisions']))
    pairs=sorted(set(pair for t,pair in events))
    initial=(z['spec']['poses'][0][0])
    crossing=25 if initial in ('left','right') else 30
    passed=any(t['pos'][0]>=crossing for t in log)
    result=dict(contact=int(bool(events)),ego=int(any('E' in p for p in pairs)),
                other=int(any('E' not in p for p in pairs)),pairs='|'.join(pairs),
                first=events[0][0]/20. if events else None,passed=int(passed and not events),
                min_gap=float(gap),v_end=log[-1]['v'][0],
                braking_branch=int(any(any(t['info'].get('guard',[])) for t in log)))
    ctrl=np.array([(t['cmd'][0],t['steer'][0]) for t in log])
    return result,states,ctrl

def analyze():
    raw=[]
    for stage,n in dict(mixed=24,confirm=16,study=16,diagnostic=8,yielding=16).items():
        before=stage if stage in ('mixed','yielding') else 'efficient_'+stage
        cases=sorted(Path(before).glob('*/full.json.gz'))
        assert len(cases)==n
        for p in cases:
            opts={'before':p,'guard':Path('guard_'+stage)/p.parent.name/'full.json.gz'}
            if stage=='yielding':
                for mode in ['gated','reduced']:
                    opts[mode]=opts['guard'].with_name(mode+'.json.gz')
            ref,x,c=read(opts['guard'])
            for mode,fp in opts.items():
                val,u,b=read(fp)
                assert np.array_equal(x[0],u[0])
                diff=np.flatnonzero(np.any(c!=b,axis=1))
                bg=np.flatnonzero(np.max(abs(x[:,1:]-u[:,1:]),axis=(1,2))>1e-5)
                if len(bg):assert len(diff) and diff[0]<bg[0]
                raw.append(dict(stage=stage,scene=p.parent.name,mode=mode,
                    equal_state=int(np.array_equal(x,u)),first_command_change=diff[0]/20. if len(diff) else None,
                    first_background_change=bg[0]/20. if len(bg) else None,**val))
    all_rows=pd.DataFrame(raw)
    all_rows.to_csv('guard_scenes.csv',index=False)
    total=all_rows.groupby(['stage','mode'])[['contact','ego','other','passed','equal_state','braking_branch']].sum()
    total['n']=all_rows.groupby(['stage','mode']).size()
    print(total.to_string());total.to_csv('guard_counts.csv')
    tests=[]
    for stage,g in all_rows.groupby('stage'):
        for key in ['contact','ego','other','passed']:
            x=g.pivot(index='scene',columns='mode',values=key)
            for ref in x:
                if ref=='guard':continue
                gain=(x[ref]-x.guard).to_numpy()
                if key=='passed':gain=-gain
                good=(gain>0).sum(); bad=(gain<0).sum();p=binomtest(good,good+bad).pvalue if good+bad else 1.
                interval=np.quantile(np.random.default_rng(32).choice(gain,(10000,len(gain)),replace=True).mean(1),[.025,.975])
                tests.append(dict(stage=stage,endpoint=key,ref=ref,n=len(gain),improved=good,worse=bad,
                    mean=gain.mean(),lo=interval[0],hi=interval[1],p=p))
    pd.DataFrame(tests).to_csv('guard_paired.csv',index=False)
if __name__=='__main__':analyze()
