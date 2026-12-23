"""Recheck logged actions with an independent polygon intersection calculation."""
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,shapely as sh
from scipy.spatial import cKDTree
from method import ACTIONS,DELAYS,vehicle_paths
from surface import corners,strips
def digest():
 for freeze in ['control.sha256','confirm.sha256','pilot/control.sha256']:
  for line in Path(freeze).read_text().splitlines():
   h,f=line.split()
   q=Path(freeze).parent/f
   if not q.exists():q=Path(f)
   assert hashlib.sha256(q.read_bytes()).hexdigest()==h, str(q)
  print(freeze,'verified')
def check(base):
 inputs=pd.read_csv(base/'actions.csv.gz')
 scr=pd.read_csv(base/'screen.csv')
 db={}
 decisions=pd.concat([pd.read_csv(base/f'{m}.csv.gz') for m in ['candidate','result']],ignore_index=True)
 key=['uid','ego','n0','n1','delay','index']
 assert not inputs.duplicated(key).any()
 assert not decisions.duplicated(key[:-1]+['method']).any()
 j=decisions.merge(inputs,on=key,how='left',validate='many_to_one',suffixes=('','_act'))
 assert len(j)==len(decisions)==len(scr[scr.code=='ok'])*2*decisions.method.nunique()
 for col in ['hit','primary','other','min_gap','first','first_id','roadfailed','risk','increment']:
  if col=='first_id':
   ids=lambda x:() if pd.isna(x) else tuple(int(float(z)) for z in str(x).split(','))
   assert (j[col].map(ids)==j[col+'_act'].map(ids)).all()
  else:assert np.allclose(j[col],j[col+'_act'],equal_nan=True)
 for k,q in j.groupby(key[:4]+['method']):
  assert len(q)==2 and q['index'].nunique()==1
 print(base,'decisions',len(j),'actions',len(inputs),'20 ms road failures',int(inputs.roadfailed.sum()),flush=True)
 tests=checks=0
 for (uid,ego,n0,n1),q in inputs.groupby(key[:4]):
  d=pd.read_csv(base/'tracks'/(uid+'.csv.gz'))
  me=d[d.id==ego].set_index('f')
  e=me.loc[n0];prev=me.loc[n0-1]
  v=np.hypot(e.x-prev.x,e.y-prev.y)*10
  s=np.array([e.x,e.y,e.yaw,e.L,e.W,v])
  town=uid.split('_')[0]
  if town not in db:
   road=np.concatenate(list(strips(town).values()))
   db[town]=(road,cKDTree(road[:,1:3]))
  road,tree=db[town]
  others=d[(d.id!=ego)&d.f.between(n0,n1)]
  target=sh.polygons(corners(others[['x','y']].values,others.yaw.values,others.L.values[:,None,None],others.W.values[:,None,None]))
  paths=vehicle_paths(s,np.arange(1,(n1-n0)*5+1)*.02)
  paths=np.concatenate([np.broadcast_to(s[:3],(2,len(ACTIONS),1,3)),paths[:,:,4::5]],axis=2)
  roll=paths[(q.delay.values>1.).astype(int),q['index'].values]
  cars=sh.polygons(corners(roll[...,:2],roll[...,2],e.L,e.W))
  ix=(others.f-n0).values
  z=road[tree.query(roll[...,:2])[1],3]
  elev=z[:,ix]-z[:,:1]+e.z
  hit=sh.intersects(cars[:,ix],target[None,:])&(np.abs(elev-others.z.values[None,:])<=2.5)
  assert (hit.any(1)==q.hit.values).all()
  first=np.where(hit,others.f.values[None,:],9999).min(1)
  assert (first==q['first'].fillna(9999).values).all()
  tests+=hit.size;checks+=len(hit)
 print(base,'box pairs checked',tests,'polygon vs projection disagreements',0,'verified actions',checks,flush=True)
if __name__=='__main__':
 digest()
 for group in ('.','confirm'):check(Path(group))
