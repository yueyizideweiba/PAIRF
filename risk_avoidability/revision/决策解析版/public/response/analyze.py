"""Recompute summary, common-observation contrasts and post-command movement."""
from pathlib import Path
import json,gzip,os,sys
import numpy as np,pandas as pd
from scipy.stats import binomtest
R=Path(__file__).resolve().parent
OUT=Path(os.environ.get('RESULTS_OUT',str(R)))
sample=pd.read_csv(R/'selected.csv')
cohorts=['idm','ppo']
if '--compile' in sys.argv:
 rec={p.stem:json.loads(p.read_text()) for p in sorted(Path('results').glob('*.json')) if p.stem.split('_')[1] in ['locked','matched','extended']}
 assert len(rec)==234
 (OUT/'result.json.gz').write_bytes(gzip.compress(json.dumps(rec,sort_keys=True,separators=(',',':')).encode(),mtime=0))
rec=json.loads(gzip.decompress(((OUT if "--compile" in sys.argv else R)/"result.json.gz").read_bytes()))
def near(rows,n):
 r={}
 for t,p,g in rows:
  if t<=n:r[(t,p)]=max(g,r.get((t,p),0.))
 return .1*sum(r.values())
def hitids(z):
 return set(z['events'])
def sta(z):
 return {v:z[v] for v in ('hit','goal','road','comp','steps')}
def gap(a,b,ids,start,n):
 # Maximum displacement under the two decisions, over shared observation times.
 g=0.
 observed=0
 for l in range(start+1,n):
  x={i:u[:2] for i,*u in a['actual'][l]};y={i:u[:2] for i,*u in b['actual'][l]}
  for i in ids & x.keys() & y.keys():
   observed+=1;g=max(g,float(np.linalg.norm(np.subtract(x[i],y[i]))))
 return (g if observed else np.nan)
def rev(z):
 steer=np.array([x['cmd'][1] for x in z['log']])
 speed=np.array(z['speeds'])
 return int(np.sum((steer[:-1]*steer[1:]<0)&(np.minimum(abs(steer[:-1]),abs(steer[1:]))>=.5)&(np.minimum(speed[:-1],speed[1:])>=10.)))
rows=[];contrasts=[];cases=[];events=[]
for q in sample.itertuples():
 for bg in cohorts:
  j=q.j
  m=rec[f'{j}_matched_{bg}'];f=rec[f'{j}_extended_{bg}'];official=rec[f'{j}_locked_{bg}']
  assert bool(m) and bool(official) and len(m)==6 and len(official)==(4 if bg=='idm' else 3)
  target=f'{min(q.rear,q.other)}-{max(q.rear,q.other)}'
  info=dict(j=j,group=q.group,kind=q.kind,ego=q.ego,bg=bg,target=target)
  a=m['pairwise'];ext=f['pairwise']
  for k,z in official.items():
   assert z['scenario']==q.scenario and z['ego']==q.ego
   rows.append(dict(**info,method=k,**sta(z),npairs=len(z['events']),early=sum(t==1 for t in z['events'].values())))
  for k,row in m.items():
   key=row.get('identical',k);z=m[key];e=f[key]
   assert z['scenario']==q.scenario and z['ego']==q.ego
   assert k in z['same']
   assert z['steps']==e['end']<=e['horizon']<=90 and all(z[l]==e[l] for l in ('hit','road','goal'))
   assert all(e['events'].get(c)==t for c,t in z['events'].items())
   if k=='nominal':
    u=official['ppo']
    assert z['events']==u['events'] and sta(z)==sta(u),(j,bg,z['events'],u['events'],sta(z),sta(u))
   pairs=sum(bool(x['pairs']) for x in z['log'])
   rows.append(dict(**info,method=k,**sta(z),npairs=len(z['events']),early=sum(t==1 for t in z['events'].values()),
    continued=len(e['events']),multi=sum(x['multi']>1 for x in z['log']),variable=pairs,
    split=sum(x['peaks'] for x in z['log']),integral=sum(x['integral_peaks'] for x in z['log']),
    has_response=int(pairs>0),target_variable=sum(target in x['pairs'] for x in z['log']),
    hard=sum(x['cmd'][0]<=-.75 for x in z['log']),interventions=sum('nominal' in x['other'] for x in z['log']),
    min_gap=min(z['gaps']),steer_switch=rev(z),time_s=z['steps']*.1))
   if k=='pairwise':
    for p,t in e['events'].items():
     eligible=[r['t'] for r in z['log'] if r['t']<t and p in r['pairs']]
     events.append(dict(**info,pair=p,step=t,variable=len(eligible),early=int(t<=1),first=eligible[0] if eligible else None,
          multi=sum(r['multi']>1 for r in z['log'][:t]),target_hit=int(target==p)))
   else:
    n=min(a['steps'],z['steps']);h=min(ext['horizon'],e['horizon'])
    div=next((t for t in range(n) if a['log'][t]['cmd']!=z['log'][t]['cmd']),-1)
    assert (div<0)==(k in a['same'])
    assert div>=0 or a['steps']==z['steps']
    assert a['actual'][:div+1]==z['actual'][:div+1]
    r=dict(**info,method=k,common=n,change=int(div>=0),first=div,earlier_end=min(ext['horizon'],e['horizon']),
     prevented=len(hitids(e)-hitids(ext)),added=len(hitids(ext)-hitids(e)),
     shifted=sum(ext['events'][i]!=e['events'][i] for i in hitids(ext)&hitids(e)),
     near_before=near(e['near'],h),near_after=near(ext['near'],h),
     prevent_ego=max(0,z['hit']-a['hit']),add_ego=max(0,a['hit']-z['hit']),prevent_road=max(0,z['road']-a['road']),add_road=max(0,a['road']-z['road']),
     lose_goal=max(0,z['goal']-a['goal']),gain_goal=max(0,a['goal']-z['goal']))
    if div>=0:
     l=a['log'][div]
     assert l['other'][k]==z['log'][div]['cmd'] and not any(k in u['other'] for u in a['log'][:div])
     ids={int(i) for pair in l['pairs'] for i in pair.split('-')}
     r.update(max_pair_displacement=gap(a,z,ids,div,n),max_rear_displacement=gap(a,z,{q.rear,q.other},div,n),
      max_ego_displacement=gap(a,z,{q.ego},div,n),involved=','.join(l['pairs']),
      decision_before=z['log'][div]['cmd'][0]*4,decision_after=l['cmd'][0]*4,integral_peak=int(l['integral_peaks']))
    contrasts.append(r)
a=pd.DataFrame(rows);c=pd.DataFrame(contrasts);e=pd.DataFrame(events)
def save(x,name): x.to_csv(OUT/(name+'.csv'),float_format='%.8f',index=False)
save(a,'episodes');save(c,'contrasts');save(e,'contact')
cols=['hit','road','goal','npairs','early','continued','steps','multi','variable','split','integral','has_response','target_variable','hard','interventions','steer_switch']
def summ(group):
 d=a.groupby(group)
 s=d[cols].sum(min_count=1);s.insert(0,'n',d.size());s['mean_comfort']=d.comp.mean()
 return s.reset_index()
s=summ(['bg','method'])
save(s,'summary');save(summ(['group','bg','method']),'by_role')
print(s.to_string(index=False));print(e.to_string(index=False))
print(c.groupby('method')[['change','added','prevented','shifted','add_ego','prevent_ego','lose_goal','gain_goal']].sum())
print(c[c.change==1][['j','bg','method','first','max_pair_displacement','max_rear_displacement','max_ego_displacement','decision_before','decision_after','involved']].to_string(index=False))
tests=[]
for m in ['ego','drop','direct','joint','nominal','pdm','hybrid','ppo']:
 for score in ['goal','hit','road','npairs','continued']:
  if score=='continued' and m in ('pdm','hybrid','ppo'):continue
  g=a[a.method.isin([m,'pairwise'])].pivot(index=['j','bg'],columns='method',values=score)
  v=g.pairwise-g[m]
  assert len(v)==78 and not v.isna().any()
  changes=(v!=0).sum();excess=(v>0).sum()
  d=v.groupby('j').sum().to_numpy()
  # The two backgrounds on a map form a single cluster in both tests.
  n=int((d!=0).sum());k=int((d>0).sum());p=binomtest(k,n).pvalue if n else 1.
  samples=np.random.default_rng(1363).choice(d,(20000,len(d)),replace=True).sum(1)/len(v)
  lo,hi=np.quantile(samples,[.025,.975])
  tests.append(dict(method=m,metric=score,positive=excess,negative=changes-excess,difference=v.mean(),lo=lo,hi=hi,p_sign=p))
save(pd.DataFrame(tests),'tests')
print('all checks passed')
