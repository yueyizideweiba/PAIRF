"""Vectorized version of the project's fixed-stride recording sampler (LevelX 25 Hz)."""
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

DOM = ('inD','rounD','highD','exiD')
CACHE = Path('revision/cache')
def build(job):
    d,r = job
    ds = DOM[d]
    rid=r+int(d==2)
    root=Path('highD_inD_exiD_rounD')/(ds+'-dataset')
    if d==2:
        root=root/'highD-dataset-v1.0'
    path=root/'data'/f'{rid:02}_tracks.csv'
    dst=CACHE/f'{d}_{r:02}.npz'
    if dst.exists() and dst.stat().st_mtime>=path.stat().st_mtime:
        with np.load(dst) as part:
            if 'baseline' in part:return
    if not path.exists() and (d,r)==(2,10): return
    cols=['id','x','y','width','height'] if d==2 else ['trackId','xCenter','yCenter','heading']
    a=pd.read_csv(path,usecols=['frame','xVelocity','yVelocity']+cols,float_precision='round_trip')
    if d==2:
        a['xCenter']=a.x+a.width/2
        a['yCenter']=a.y+a.height/2
        a['trackId']=a.id
    tid=a.trackId.to_numpy()
    f=a.frame.to_numpy()
    xy=a[['xCenter','yCenter']].to_numpy()
    v=a[['xVelocity','yVelocity']].to_numpy()
    speed=np.hypot(*v.T)
    assert np.all((np.diff(f)==1)|(np.diff(tid)!=0)),path
    left=a.groupby('trackId').cumcount(ascending=False).to_numpy()
    ix=np.flatnonzero((f>=20)&(f<f.max()+1-75)&(f%5==0)&(left>=60))
    score=left.clip(max=75)+5*speed.clip(max=20)
    t=pd.DataFrame(dict(frame=f[ix],slow=speed[ix]<1,score=score[ix]),index=ix)
    best=t.groupby(['frame','slow']).score.idxmax().unstack().reindex(columns=[False,True])
    n=800 if r<6 else 400
    keep=best.iloc[np.linspace(0,len(best)-1,min(n,len(best))).round().astype(int)]
    x,y=keep.to_numpy().T
    i=np.where((np.isnan(x)|(np.arange(len(x))%3==2))&~np.isnan(y),y,x).astype(int)
    i=i[left[i]>=75]
    yaw=np.arctan2(v[i,0],v[i,1])
    if d!=2:
        h=np.radians(a.heading.to_numpy()[i])
        yaw=np.where(speed[i]>.5,yaw,np.arctan2(np.cos(h),np.sin(h)))
    c,s=np.cos(yaw),np.sin(yaw)
    rot=np.stack([c,-s,s,c],1).reshape(-1,2,2)
    j=i[:,None]+np.arange(-19,1)
    m=j>=0
    j=j.clip(min=0)
    m&=(tid[j]==tid[i,None]) & (f[j]==f[i,None]+np.arange(-19,1))
    hist=np.concatenate([(xy[j]-xy[i,None])@rot,v[j],m[...,None]],2)*m[...,None]
    gt=(xy[i[:,None]+np.arange(5,76,5)]-xy[i,None])@rot
    vl=(v[i,None]@rot)[:,0]
    nei=np.zeros((len(i),15,5))
    groups=a.groupby('frame').indices
    for k,b in enumerate(i):
        z=groups[f[b]]
        z=z[z!=b]
        z=z[np.argsort(np.linalg.norm(xy[z]-xy[b],axis=-1),kind='stable')[:15]]
        nei[k,:len(z),:2]=(xy[z]-xy[b])@rot[k]
        nei[k,:len(z),2:4]=v[z]-v[b]
        nei[k,:len(z),4]=1
    ids=np.stack([np.full(len(i),q) for q in (d,r,rid)]+[tid[i],f[i],np.full(len(i),25)],1)
    hy=np.arctan2(v[j,0],v[j,1])
    if d!=2:
        h=np.radians(a.heading.to_numpy()[j])
        hy=np.where(speed[j]>.5,hy,np.arctan2(np.cos(h),np.sin(h)))
    rel=hy-yaw[:,None]
    baseline=np.concatenate([hist[:,:,:2],hist[:,:,2:4]@rot,
            (hist[:,:,2:4]-v[i,None])@rot*m[...,None],
            np.cos(rel)[...,None]*m[...,None],np.sin(rel)[...,None]*m[...,None],m[...,None]],-1)
    np.savez(dst,baseline=baseline.astype('f'),ids=ids,hist=hist.astype('f'),gt=gt.astype('f'),vl=vl.astype('f'),nei=nei.astype('f'))
    print(ds,r,len(i),flush=True)

def load(recs):
    parts=[]
    for d in range(4):
        for r in recs:
            if (d,r)==(2,10):continue
            with np.load(CACHE/f'{d}_{r:02}.npz') as a:
                parts.append({k:a[k] for k in a})
    return {k:np.concatenate([a[k] for a in parts]) for k in parts[0]}

def aligned(test):
    with np.load('runs/journal/forecasts.npz') as a:
        lut={tuple(row):i for i,row in enumerate(a['ids'])}
        ix=[lut[tuple(z)] for z in test['ids']]
        assert len(set(ix))==len(a['ids'])==len(ix)
        assert np.max(abs(a['gt'][ix]-test['gt']))<1e-4
        return {k:a[k][ix] for k in a}

if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(build,[(d,r) for r in range(16) for d in range(4)]))
    print([len(load(range(i,j))['ids']) for i,j in [(0,6),(6,8),(8,12),(12,16)]])
    aligned(load(range(12,16)))
