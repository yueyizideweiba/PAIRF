"""Preselect on first-observation geometry, no rollout or future ground truth."""
import sys,gzip,hashlib,json,os
import numpy as np,pandas as pd,orjson
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
def load(j):
 d=gzip.decompress((Path('raw')/f'{j}.json.gz').read_bytes())
 assert hashlib.sha256(d).hexdigest()==meta.loc[j].sha256
 o=orjson.loads(d)
 assert o['scenario_id']==meta.loc[j].scenario
 return o
def candidates(objects):
 ids=np.array([i for i,t in enumerate(objects) if t['valid'][0] and t['type']=='vehicle'])
 if len(ids)<3 or sum(t['valid'][0] for t in objects)>128:return
 def read(t):
  p=t['position'][0]; v=t['velocity'][0]
  return [p['x'],p['y'],p['z'],v['x'],v['y'],t['heading'][0],t['length'],t['width']]
 x=np.array([read(objects[j]) for j in ids])
 n=len(ids)
 v=x[:,3:5];speed=np.linalg.norm(v,axis=1)
 e=np.stack([np.cos(x[:,5]),np.sin(x[:,5])],-1)
 f=e[:,::-1]*[-1.,1.]
 d=x[None,:,:2]-x[:,None,:2]
 dx=(d*e[:,None]).sum(-1);dy=(d*f[:,None]).sum(-1)
 same=abs(x[:,None,2]-x[None,:,2])<2.5
 dot=e@e.T
 ac=abs(dot);as_=abs(e@f.T)
 l=x[:,6]*.5;w=x[:,7]*.5
 gapx=abs(dx)-(l[:,None]+ac*l+as_*w)
 gapy=abs(dy)-(w[:,None]+as_*l+ac*w)
 g=np.maximum(gapx,gapy)
 g=np.maximum(g,g.T)
 invalid=(same & (g<.15) & ~np.eye(n,dtype=bool)).any(0)
 # For each moving car R, follow the closest moving leader E, ahead or about
 # to merge from the side. Check a distinct third car X near R's 0.5–4s path.
 yrel=((v[None]-v[:,None])*f[:,None]).sum(-1)
 follows=same&(dot>.76)&(dx>0)&(gapx>.25)&(gapx<np.minimum(30,3*speed[:,None]+5.))&((gapy<.5)|((abs(dy+1.5*yrel)<2)&(gapy<2)))
 for r,i in enumerate(np.where(follows,dx,1e6).argmin(1)):
  if not follows[r,i] or speed[r]<1.5 or speed[i]<1.5 or invalid[r] or invalid[i]:continue
  t=np.arange(0,4.01,.1)
  travel=0.;u=speed[r];head=speed[i];hgap=gapx[r,i]
  tracks=[]
  for a in t:
   tracks.append(x[r,:2]+travel*e[r])
   prior=1+max(0.,1.5*u+u*(u-head)/(2*np.sqrt(3.)))
   uu=max(0,u+.1*np.clip(1-(u/15)**4-(prior/max(.1,hgap))**2,-6.,1.))
   hgap+=.1*head-.05*(u+uu)
   travel+=.05*(u+uu);u=uu
  # Only a passive, short kinematic projection of the follower at reference speed.
  # No candidate-dependent variables, future positions or simulation outcomes.
  z=x[None,:,:2]+v[None,:,:]*t[:,None,None]-np.asarray(tracks)[:,None,:]
  gx=abs(z@e[r])-(l[r]+ac[r]*l+as_[r]*w)
  gy=abs(z@f[r])-(w[r]+as_[r]*l+ac[r]*w)
  hx=abs((z*e).sum(-1))-(l+ac[r]*l[r]+as_[r]*w[r])
  hy=abs((z*f).sum(-1))-(w+as_[r]*l[r]+ac[r]*w[r])
  g2=np.maximum.reduce((gx,gy,hx,hy))
  minima=g2[5:].min(0)
  time=t[g2[5:].argmin(0)+5]
  valid=(np.arange(n)!=i)&(np.arange(n)!=r)&(speed>1.)&~invalid&same[r]&(minima<2.5)
  valid&=(dot[r]<.92)|(dx[r]<0)|(abs(dy[r])>2.5)
  for k in np.flatnonzero(valid):
   kind='cross' if dot[r,k]<.92 else ('rear' if abs(dy[r,k])<=2.5 else 'side')
   yield dict(ego=int(ids[i]),rear=int(ids[r]),other=int(ids[k]),kind=kind,v=speed[i],vr=speed[r],gap=gapx[r,i],headway=gapx[r,i]/speed[r],third_now=g[r,k],third_proj=minima[k],time=time[k],closing=g[r,k]-minima[k])
if __name__=='__main__':
 meta=pd.read_csv(BASE/'waymo_pool.csv').set_index('j')
 q={s['j']:s for s in map(json.loads,gzip.open(BASE/'map_evidence.jsonl.gz')) if s['j']>=9386}
 used=meta.selected.copy()
 for name,key in [('test','j'),('secondary','parent'),('motorway_cases','j'),('role_cases','parent')]:
  used |= meta.index.isin(pd.read_csv(BASE/(name+'.csv'))[key])
 pool=meta[meta.disjoint&~used]
 pts=list(meta.loc[used,['x','y','z']].values)
 lanes={h for j in meta.index[used] for h in q[j]['lanes']}
 def overlaps(j):
  return bool(lanes.intersection(q[j]['lanes'])) or np.linalg.norm(np.array(pts)-meta.loc[j,['x','y','z']].to_numpy(float),axis=1).min()<=75.
 rows=[]; pre=[]
 for j,st in pool.iterrows():
  if overlaps(j):continue
  pre.append(j)
  for item in candidates(load(j)['objects']):
   rows.append(dict(parent=j,scenario=st.scenario,orig=st.ego,sdc=st.ego==item['ego'],**item))
 print('all, apart from historic, exclude old cases, filter lanes/75m, triples, parent maps',len(meta),sum(meta.disjoint),len(pool),len(pre),len(rows),len(set(x['parent'] for x in rows)))
 a=pd.DataFrame(rows)
 a=a.sort_values(['sdc','third_proj','headway','parent','ego','rear','other'],ascending=[False,True,True,True,True,True,True])
 print(a.groupby(['sdc','kind']).parent.nunique())
 picked=[]
 for row in a.itertuples():
  j=row.parent
  if overlaps(j):continue
  pts.append(meta.loc[j,['x','y','z']].to_numpy(float));lanes.update(q[j]['lanes']);picked.append(row.Index)
 a.to_csv(ROOT/'pool.csv',index=False)
 b=a.loc[picked]
 print(b.groupby(['sdc','kind']).parent.nunique())
 print(b.head(20).to_string(index=False))
 b.to_csv(ROOT/'eligible.csv',index=False)
 b=b.copy()
 b['j']=np.where(b.sdc,b.parent,15001+np.cumsum(~b.sdc)-1)
 b['group']=np.where(b.sdc,'sdc','role')
 b.to_csv(ROOT/'selected.csv',index=False)
