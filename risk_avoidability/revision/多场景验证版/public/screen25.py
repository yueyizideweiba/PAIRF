"""Predefined first-frame chain pressure across previously unsimulated maps."""
import os,sys,gzip,orjson,hashlib,numpy as np,pandas as pd
from pathlib import Path
v,b,u,p=[Path(os.environ[k]) for k in ('V','B','U','P')]
tab=pd.read_csv(b/'cohort.csv.gz',dtype={'scenario':str}).set_index('j').sort_index()
assert len(tab)==4234 and tab.index.is_unique and tab.scenario.is_unique
def row(j):
 r=tab.loc[j]
 path=(u if j<7712 else p)/'raw'/f'{j}.json.gz'
 raw=gzip.decompress(path.read_bytes());d=orjson.loads(raw);assert d['scenario_id']==r.scenario
 k=d['metadata']['sdc_track_index'];obs=d['objects']
 assert k==r.ego
 def state(x):
    z=x['position'][0];v=x['velocity'][0]
    return [z['x'],z['y'],z['z'],v['x'],v['y'],x['length'],x['width']]
 s=np.array([state(a) for a in obs]); speed=np.hypot(s[:,3],s[:,4])
 good=np.array([a['valid'][0] and a['type']=='vehicle' for a in obs],bool)&(abs(s[:,2]-s[k,2])<=2.5)&(speed>=1)
 h=s[k,3:5]/speed[k];z=np.array([-h[1],h[0]])
 f=(s[:,:2]-s[k,:2])@h;l=(s[:,:2]-s[k,:2])@z
 vh=s[:,3:5]@h;vl=s[:,3:5]@z
 follow=good&(f<-.1)&(f>=-50)&(vh>=1)&(abs(vl)<vh*.5)&(abs(l)<=2.85)
 if not follow.any():return
 idx=np.flatnonzero(follow)
 i=idx[f[idx].argmax()]
 gaps=-f[i]-(s[k,5]+s[i,5])*.5
 if gaps<.2 or gaps>35:return
 dxy=s[:,:2]-s[i,:2];dv=s[:,3:5]-s[i,3:5];dd=np.linalg.norm(dxy,axis=1)
 t=-(dv*dxy).sum(1)/np.maximum((dv**2).sum(1),1e-5)
 residual=np.linalg.norm(dxy+t.clip(0,5)[:,None]*dv,axis=1)
 pressure=good&(dd<60)&(dd>2)&(np.arange(len(good))!=k)
 if not pressure.any():return
 rear=pressure&(f<f[i]-.1)&(vh>=1)&(abs(vl)<vh*.5)&(abs(l-l[i])<=2.85)
 if rear.any():
    idx2=np.flatnonzero(rear);z=idx2[f[idx2].argmax()]
    head=(f[i]-f[z]-(s[z,5]+s[i,5])*.5)/vh[z]
 else: head=100.;z=-1
 cross=pressure&(t>.1)&(t<=5)&(residual<6)&(abs(vl)>abs(vh)*.5)
 if cross.any():
    ids=np.flatnonzero(cross);c=ids[residual[ids].argmin()]
 else:c=-1
 return [j,r.scenario,k,i,z,c,speed[k],gaps/vh[i],head, float(residual[c]) if c>=0 else 100,int(good.sum()),hashlib.sha256(raw).hexdigest()]
if __name__=='__main__':
 slot,steps=map(int,sys.argv[1:])
 runs=tab.query('not included and speed>=2 and moving>=2').index.to_list()
 print(len(runs),flush=True)
 rows=[]
 for j in runs[slot::steps]:
    val=row(j)
    if val:rows.append(val)
 cols='j scenario ego follower tail cross speed h1 h2 near moving digest'.split()
 pd.DataFrame(rows,columns=cols).to_csv(b/f'screen{slot}.csv',index=False)
