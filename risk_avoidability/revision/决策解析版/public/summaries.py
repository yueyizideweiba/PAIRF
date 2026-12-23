"""Pre-specified contrasts, per-scene outcomes, and paired common-time scoring."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binomtest
import gzip,json,sys
B=Path(__file__).parent
if '--store' in sys.argv:
 root=Path('results')
 keys=sorted(root.glob('*.json'))
 entries={q.stem:json.loads(q.read_bytes()) for q in keys}
 if '--include-pilots' in sys.argv:
    # Keep development runs in a distinct phase. Never borrow any evaluation data.
    archive=json.loads(gzip.decompress((B/'episodes.json.gz').read_bytes()))
    assert not any(k.split('_')[1] in ('control','revised') for k in entries)
    entries.update({k:v for k,v in archive.items() if k.split('_')[1] in ('control','revised')})
    entries=dict(sorted(entries.items()))
 (B/'episodes.json.gz').write_bytes(gzip.compress(json.dumps(entries,separators=(',',':')).encode(),mtime=0))
else:
 entries=json.loads(gzip.decompress((B/'episodes.json.gz').read_bytes()))
def events(z,end=None):
 return {k:t for k,t in z['events'].items() if end is None or t<=end}
def near(z,end):
 vals={}
 for t,k,v in z['near']:
    if t<=end and t<z['events'].get(k,99):vals[t,k]=max(vals.get((t,k),0.),v)
 return .1*sum(vals.values())
def record(z):
 return {k:z[k] for k in ('j','scenario','bg','hit','goal','road','steps','comp','ego','n','events')}
def base(j,bg):
 d=entries[f'{j}_locked_{bg}'].copy()
 if j<14000 and bg=='idm':
    d.update(entries[f'{j}_extra_idm'])
    d['smart']=entries[f'{j}_smart_idm']
    for k,z in entries[f'{j}_all_idm'].items():
        if k=='ppo' and 'hit'in z:assert record(d[k])==record(z)
        elif k!='ppo':d['default_'+k]=z
 return d
def expand(j,bg,phase):
 a=entries[f'{j}_{phase}_{bg}']
 return {m:(a[z['identical']] if 'identical'in z else z) for m,z in a.items()}
def evaluate(j,bg,group,phase):
 native=base(j,bg)
 mine=expand(j,bg,phase)
 if not mine:
    assert j==11342 and all('hit'not in d for d in native.values())
    return
 assert set(mine)=={'joint','ego','direct','drop','nominal'}
 assert record(mine['nominal'])==record(native['ppo']),(j,bg,record(mine['nominal']),record(native['ppo']))
 trials={**native,**mine}
 h=mine['joint']
 for name,z in trials.items():
    assert (z['scenario'],z['ego'],z['n'])==(h['scenario'],h['ego'],h['n'])
    row=dict(group=group,phase=phase,method=name,**record(z))
    row.pop('events')
    row.update(npairs=len(z['events']),any_contact=int(bool(z['events'] or z['hit'])),early=sum(t<=1 for t in z['events'].values()),
       clear=int(z['goal'] and not z['hit'] and not z['road'] and not z['events']),clean_goal=int(z['goal'] and not z['hit'] and not z['road']))
    if 'log'in z:
       log=z['log']
       assert len(log)==z['steps']
       assert name in z['same']
       row.update(multi=sum(x['multi']>1 for x in log),affected=sum(bool(x['pairs']) for x in log),split=sum(x['peaks'] for x in log),
          changed_nominal=int('nominal'not in z['same']),changed_drop=int('drop'not in z['same']),changed_direct=int('direct'not in z['same']),changed_ego=int('ego'not in z['same']),
          steer=sum(x['options'][name]>=(5 if phase!='control' else 4) and 'nominal'in x['other'] for x in log),
          actions=sum('nominal'in x['other']for x in log),near=near(z,z['steps']),hard=int(any(x['cmd'][0]<=-1 for x in log)))
    rows.append(row)
    for k,t in z['events'].items():
       eligible=None
       if 'log'in z:eligible=sum(k in x['pairs'] for x in z['log'] if x['t']<t)
       contacts.append(dict(phase=phase,group=group,j=j,bg=bg,method=name,pair=k,step=t,variable=eligible))
    if name in ('joint','ppo') or name.startswith('default_'):continue
    # Stop event counts at the common observation endpoint as a censoring diagnostic.
    end=min(z['steps'],h['steps'])
    ref=events(z,end);joint=events(h,end)
    q=dict(group=group,phase=phase,bg=bg,j=j,method=name,end=end,
           removed_ego=int(z['hit'] and not h['hit']),added_ego=int(h['hit'] and not z['hit']),
           removed_goal=int(z['goal'] and not h['goal']),added_goal=int(h['goal'] and not z['goal']),
           removed_road=int(z['road'] and not h['road']),added_road=int(h['road'] and not z['road']),
           removed_neigh=len(set(ref)-set(joint)),added_neigh=len(set(joint)-set(ref)),
           pre_time=sum(ref[k]!=joint[k] for k in set(ref)&set(joint)))
    if 'log'in z:
       assert (name in h['same'])==('joint' in z['same'])
       delta=[x['t'] for x in h['log'] if name in x['other']]
       control=[x['t'] for x in z['log'] if 'joint'in x['other']]
       assert (delta or [-1])[0]==(control or [-1])[0],(j,bg,name)
       q.update(near_diff=near(h,end)-near(z,end),change=int(len(delta)>0),first=(delta or [-1])[0],ranking=len(delta))
       if delta:
          t=delta[0]
          assert h['log'][t]['other'][name]==z['log'][t]['cmd']
          assert z['log'][t]['other']['joint']==h['log'][t]['cmd']
          for d in h['log'][:t]: assert d['cmd']==z['log'][d['t']]['cmd']
    matches.append(q)
if __name__=='__main__':
 rows=[];contacts=[];matches=[]
 for file,group,phases in [('test.csv','SDC',['control','revised','fixed']),('secondary.csv','role',['revised','fixed'])]:
    for j in pd.read_csv(B/file).j:
        for bg in ('idm','ppo'):
            for phase in phases:
                if f'{j}_{phase}_{bg}' not in entries and '--partial' in sys.argv:continue
                evaluate(j,bg,group,phase)
 a=pd.DataFrame(rows);b=pd.DataFrame(matches);c=pd.DataFrame(contacts)
 by=['phase','group','bg','method']
 scols=['hit','road','goal','clean_goal','npairs','early','any_contact','clear','multi','affected','split','changed_nominal','changed_drop','changed_direct','changed_ego','steer','actions','hard','steps']
 s=a.groupby(by)[scols].sum(min_count=1).join(a.groupby(by).size().rename('scenes')).join(a.groupby(by).comp.mean())
 print(s.query('phase=="fixed"')[['scenes','hit','road','goal','npairs','clear','affected','changed_ego','changed_drop','comp']].round(4).to_string())
 print(b.query('change>0 and method!="nominal"').to_string(index=False))
 if '--partial'in sys.argv:sys.exit(0)
 rng=np.random.default_rng(52101)
 tests=[]
 for key,q in b.groupby(by,sort=True):
    for metric in ['ego','goal','road','neigh','near']:
        if metric=='near':
            if q.near_diff.isna().any():continue
            d=q.near_diff.values
        else:d=(q['added_'+metric]-q['removed_'+metric]).values
        d=np.asarray(d,dtype=float)
        scale=1. if metric=='near' else 100.
        up=sum(d>0);down=sum(d<0)
        lo,hi=np.percentile(d[rng.integers(len(q),size=(20000,len(q)))].mean(1),[2.5,97.5])
        tests.append(dict(zip(by,key),metric=metric,n=len(q),negative=down,positive=up,mean=d.mean()*scale,lo=lo*scale,hi=hi*scale,
           p=binomtest(up,up+down).pvalue if up+down else 1.))
 for name,out in [('episodes',a),('contrasts',b),('contacts',c),('summary',s.reset_index()),('tests',pd.DataFrame(tests))]:
    out.to_csv(B/(name+'.csv'),index=False,float_format='%.9f')
 print('inherited identical PPO matches',len(a.query('method=="nominal"')))
