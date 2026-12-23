"""Sensitivity of visual examples to linear resampling of 10 Hz background logs."""
from pathlib import Path
import numpy as np,pandas as pd
from render import Case,CASES
from method import ACTIONS,vehicle_paths
from evaluate import gaps
from scipy.interpolate import interp1d
out=[]
for spec in CASES:
 c=Case(spec);e=c.e
 root='confirm/' if c.ego==1236 else ''
 logged=pd.read_csv(root+'tracks/'+c.uid+'.csv.gz')
 prev=logged[(logged.f==c.n0-1)&(logged.id==c.ego)].iloc[0]
 s=np.array([e.x,e.y,e.yaw,e.L,e.W,np.hypot(e.x-prev.x,e.y-prev.y)*10])
 candidates=pd.concat([pd.read_csv(root+x+'.csv.gz') for x in ['result','candidate']])
 delay=1.1 if root else .7
 for hz in (10,50,100):
  clock=np.arange(1,c.early*hz//10+1)/hz
  dense=vehicle_paths(s,clock)[int(delay>1)]
  xy=np.arange(c.early+1)/10
  for method,label in c.meth:
   if method=='record':
    arr=c.rec.copy();arr[:,2]=np.unwrap(arr[:,2])
    p=interp1d(xy,arr,axis=0)(clock)
   else:
    r=candidates[(candidates.uid==c.uid)&(candidates.ego==c.ego)&(candidates.early==c.early)&(candidates.delay==delay)&(candidates.method==method)].iloc[0]
    p=dense[int(r['index'])]
   worst=999;ident=None
   for vid,v in c.bodies.groupby('id'):
    x=(v.sort_values('f').f.values-c.n0)/10
    if len(x)<2:continue
    vals=v.sort_values('f')[['x','y','yaw','L','W']].values
    vals[:,2]=np.unwrap(vals[:,2])
    for idx in np.split(np.arange(len(x)),np.where(np.diff(x)>.10001)[0]+1):
     if len(idx)<2:continue
     valid=(clock>=x[idx[0]])&(clock<=x[idx[-1]])
     obs=interp1d(x[idx],vals[idx],axis=0)(clock[valid])
     distance=gaps(*p[valid].T,e.L,e.W,*obs.T).min(initial=999)
     if distance<worst:worst=distance;ident=vid
   out.append(dict(uid=c.uid,ego=c.ego,method=method,delay=delay,hz=hz,gap=worst,actor=ident))
pd.DataFrame(out).to_csv('interpolate.csv',index=False)
print(pd.DataFrame(out).pivot(index=['uid','method'],columns='hz',values='gap'))
