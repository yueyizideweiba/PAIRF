"""Independent camera, intervention, temporal and paired checks for the illustrated cases."""
from pathlib import Path
import pandas as pd,numpy as np,gzip,json,os,hashlib
from scipy.stats import binomtest
from media import cases
import sys
sys.path.insert(0,'closed')
from layout import coord
def data(p):return json.loads(gzip.decompress(Path(str(p)+'.json.gz').read_bytes()))
def onset(doc):
 start=doc['log'][0]['frame'];v={}
 for f,x,y,_ in doc['collisions']: v.setdefault(''.join(sorted([x,y])),f-start)
 return v
rows=[];tracks={}
for key,(n,title,ms,t,stops) in cases.items():
 ds=[]
 for m in ms:
  loc=Path('camera')/n/m
  if m=='margin':loc=Path('altcam')/n/'lean'
  if key=='10':loc=Path('closecam')/('trial' if m=='margin' else 'orig')/n/'lean'
  doc=data(loc);ev=onset(doc);stop=min([f for p,f in ev.items() if 'E' in p]+[135]);log=doc['log'];ds.append(doc)
  if m=='only_primary':
   common=data(Path('samegrid' if key=='01' else 'sameall')/n/m)
   assert ev==onset(common)
   assert all(all(x[k]==y[k] for k in ['cmd','cause','steer','v','pos','xyz']) for x,y in zip(log[:stop+1],common['log'][:stop+1]))
  if key=='07' and m=='margin':
   common=data('revisedall/third_middle2/lean')
   assert all(all(x[k]==y[k] for k in ['cmd','cause','steer','v','pos','xyz','info']) for x,y in zip(log,common['log']))
  for f,r in enumerate(log[:stop+1]):
   q=log[min(26,f//5)*5]['info'];i=q['k'];by=q.get('by_pair')
   rows.append(dict(clip=key,case=n,method=m,source=str(loc),step=f,t_s=f/20,decision_s=min(26,f//5)*.25,
    target_m=q['target'],brake_request=q['brake'],E_speed=r['v'][0],X_speed=r['v'][1],Y_speed=r['v'][2],
    E_cmd=r['cmd'][0],E_steer=r['steer'][0],Y_cmd=r['cmd'][2],Y_cause=r['cause'][2],
    EX=by[i][0] if by else None,EY=by[i][1] if by else None,
    contact_onset='|'.join(p for p,u in ev.items() if u==f)))
  tracks.setdefault(key,[]).append(dict(method=m,end=stop,events=ev))
 for v in ds[1:]:
  assert v['spec']==ds[0]['spec']
  assert all(all(x[k]==y[k]for k in ['pos','v','xyz','err']) and x['cmd'][1:]==y['cmd'][1:] and x['steer'][1:]==y['steer'][1:] for x,y in zip(ds[0]['log'][:t+1],v['log'][:t+1]))
 changes=[min([i for i,(x,y)in enumerate(zip(ds[0]['log'],v['log'])) if x['cmd'][0]!=y['cmd'][0] or x['steer'][0]!=y['steer'][0]]+[136])for v in ds[1:]]
 assert min(changes)==t,(key,t,changes)
 if key=='01':
  assert all(x['info'].get('brake')==y['info'].get('brake') for x,y in zip(ds[1]['log'][:59],ds[2]['log'][:59]))
  assert min(i for i,r in enumerate(ds[1]['log'])if r['cause'][2] in ['follow0','urgent0','conflict0'])==50
 if key=='07':
  l=ds[1]['log'][30]
  a=coord(np.load('closed/Town05.npz')['hmid'],*l['xyz'][3][:2])[0]-l['pos'][0]
  print('A distance and threshold at 1.50s',a,4.79178+2+.4*l['v'][0])
pd.DataFrame(rows).to_csv('audit/timeline.csv',index=False)
z=pd.read_csv('audit/isolation.csv',keep_default_na=False)
x=z[z.scope=='grid'].pivot(index='scene',columns='method',values='pairs')
y=pd.read_csv('audit/grid_cases.csv',keep_default_na=False);y=y[y.method=='no_steer'].set_index('scene')
wins=x[(x.one_responding=='EY')&(x.lean=='')&(y.loc[x.index].pairs=='EX')].index
print('Grid with three outcomes',len(wins),wins)
assert len(wins)==10
print(z[(z.scope=='grid') & (z.method=='lean') & z.scene.isin(wins)].sort_values('ego_gap_pre',ascending=False)[['scene','min_X','min_Y','ego_gap_pre']])
pairs=[]
for s in ['all','fresh','close']:
 d=pd.read_csv('audit/restricted_'+s+'.csv',keep_default_na=False).query('batch!="third"')
 for c in ['ego','neighbor','contact','done','short','strong_brake','lateral','offroad']:
  x=d.pivot(index=['batch','scene'],columns='method',values=c);v=x.restricted-x.published
  n=(v!=0).sum();inc=sum(v>0);dec=sum(v<0)
  pairs.append([s,c,len(v),x.published.sum(),x.restricted.sum(),dec,inc,binomtest(dec,n).pvalue if n else 1.])
p=pd.DataFrame(pairs,columns=['sample','metric','n','current','trial','removed','added','exact_p']);p.to_csv('audit/trial_pairs.csv',index=False)
print(p.to_string(index=False))
print('OK')
