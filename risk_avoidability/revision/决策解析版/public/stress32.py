"""Secondary study. Look for a crossing or converging vehicle faced by a real follower."""
from pathlib import Path
import gzip,hashlib,numpy as np,pandas as pd, orjson
root=Path(__file__).parent

def potential(a):
 objs=a['objects']
 if sum(o['valid'][0] for o in objs)>128:return []
 ids=np.array([i for i,o in enumerate(objs) if o['valid'][0] and o['type']=='vehicle'])
 if len(ids)<3:return []
 def read(o):
    x=o['position'][0];v=o['velocity'][0]
    return x['x'],x['y'],x['z'],v['x'],v['y'],o['heading'][0],o['length'],o['width']
 s=np.array([read(objs[i]) for i in ids])
 v=s[:,3:5]
 sp=np.linalg.norm(v,axis=1)
 axes=np.stack([np.cos(s[:,5]),np.sin(s[:,5])],1)
 d=s[None,:,:2]-s[:,None,:2];dv=v[None,:,:]-v[:,None,:]
 f=(d*axes[:,None,:]).sum(-1)
 l=(d*axes[:,None,[1,0]]*[-1.,1.]).sum(-1)
 same=(abs(s[:,None,2]-s[None,:,2])<2.5)&(abs(l)<2.2)&(axes@axes.T>.9)
 following=same&(f>0)
 gap=np.where(following,f-.5*(s[:,None,6]+s[None,:,6]),1e3)
 rows=[]
 for j,i in enumerate(gap.argmin(1)):
    if sp[i]<.8 or sp[j]<1 or gap[j,i]<.3 or gap[j,i]>min(25.,2.5*sp[j]+4.):continue
    # Compare two short head-vehicle speed changes under one following model.
    a=np.arange(0,4.01,.1)
    head=np.full(3,sp[i]);rear=np.full(3,sp[j]);g=np.full(3,gap[j,i]);dist=np.zeros(3)
    pos=[]
    for t in a:
       pos.append(s[j,:2]+dist[:,None]*axes[j])
       ref=1+np.maximum(0,1.5*rear+rear*(rear-head)/(2*np.sqrt(3)))
       accel=np.clip(1-(rear/15)**4-(ref/np.maximum(.1,g))**2,-6.,1.)
       hu=np.maximum(0,head+.1*(np.array([-4.,0.,2.]) if t<.8 else 0.))
       ru=np.maximum(0,rear+.1*accel)
       dist+=.05*(rear+ru)
       g+=.05*(head+hu-rear-ru)
       head=hu;rear=ru
    pos=np.array(pos)
    approach=np.linalg.norm(s[None,None,:,:2]+v[None,None,:,:]*a[:,None,None,None]-pos[:,:,None,:],axis=-1)
    clearance=approach[5:].min(0)
    spread=np.ptp(clearance,axis=0)
    close=(sp>1)&(abs(s[:,2]-s[j,2])<2.5)&(clearance.min(0)<6)&(spread>.2)&(np.arange(len(s))!=i)&(np.arange(len(s))!=j)
    conflict=close&((axes@axes[j])<.90)
    for k in np.flatnonzero(close):
       if not conflict[k] and not (same[j,k] and f[j,k]<0): continue
       rows.append(dict(ego=int(ids[i]),rear=int(ids[j]),other=int(ids[k]),kind='cross' if conflict[k] else 'rear',speed=sp[i],gap=gap[j,i],spread=spread[k],nearest=clearance[:,k].min()))
 return rows

if __name__=='__main__':
 w=pd.read_csv(root/'waymo_pool.csv')
 excluded=w.selected|w.j.isin(pd.read_csv(root/'test.csv').j)|w.j.isin(pd.read_csv(root/'motorway_cases.csv').j)|w.j.isin(pd.read_csv(root/'role_cases.csv').parent)
 q={s['j']:s for s in map(orjson.loads,gzip.open(root/'map_evidence.jsonl.gz')) if s['j']>=9386}
 lanes={h for j in w.j[excluded] for h in q[j]['lanes']}
 xyz=list(w.loc[excluded,['x','y','z']].values)
 pool=w[w.disjoint & ~excluded]
 rows=[]
 for rec in pool.itertuples():
    raw=gzip.decompress(Path(f'raw/{rec.j}.json.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==rec.sha256
    for row in potential(orjson.loads(raw)):
       rows.append(dict(parent=rec.j,orig=rec.ego,scenario=rec.scenario,**row))
 r=pd.DataFrame(rows)
 r=r.sort_values(['kind','spread','parent','ego'],ascending=[True,False,True,True])
 print(len(pool),len(r),r.parent.nunique(),r.groupby('kind').size())
 picked=[]
 for row in r.itertuples():
    j=row.parent
    pt=np.array([q[j][k] for k in ('x','y','z')])
    if lanes.intersection(q[j]['lanes']) or np.min(np.linalg.norm(np.array(xyz)-pt,axis=1))<=75:continue
    lanes.update(q[j]['lanes']);xyz.append(pt)
    picked.append(row.Index)
 a=r.loc[picked].groupby('kind',sort=False).head(16).copy()
 a['j']=np.arange(len(a))+14001
 print(a.to_string(index=False))
 r.to_csv(root/'secondary_pool.csv',index=False)
 a.to_csv(root/'secondary.csv',index=False)
