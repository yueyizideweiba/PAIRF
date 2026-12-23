"""Check location independence and replay the site/extra selection, given the LevelX files."""
from pathlib import Path
import sys
import pandas as pd,numpy as np
out=Path(__file__).resolve().parent
pkg=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else out.parent
track=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else pkg/'project'/'highD_inD_exiD_rounD'
f=pd.read_csv(pkg/'calib/recordings.csv')
a=pd.read_csv(pkg/'predict/ranking.csv.gz')
def select(s,r):
 p=track/(s+'-dataset')
 high=(s=='highD')
 if high:p=p/'highD-dataset-v1.0'
 return str(p/'data'/f'{r:02d}_')
def record(s,r):
 m=pd.read_csv(select(s,r)+'recordingMeta.csv').iloc[0]
 return int(m.locationId),float(m.duration)
f[['location','duration']]=np.array([record(s,r) for s,r in f[['dataset','r']].values])
f.location=f.location.astype(int)
f['loc']=f.dataset+'_'+f.location.astype(str)
assert not f[['dataset','r']].duplicated().any()
groups=f.groupby('part').loc.agg(set)
assert len(groups.site)==7 and not groups.site.intersection(groups.train|groups.val|groups.logit|groups.cal|groups.main)
assert len(groups.extra&groups.site)==5 and groups.extra-groups.site=={'inD_2'}
b=a.groupby(['ds','r','group']).hit.agg(['sum','size']).reset_index().rename(columns={'ds':'dataset','sum':'positive','size':'starts'})
f=f.merge(b,on=['dataset','r'],how='left')
f.to_csv(out/'location_check.csv',index=False)
print(f.groupby(['part','loc']).starts.sum(),flush=True)
def check(s,r,part,loc,duration):
    x=select(s,r)
    meta=pd.read_csv(x+'tracksMeta.csv').set_index('id' if s=='highD' else 'trackId')
    fs=np.arange(25,int(duration*25)-75,125)
    keep=set(fs)
    grouped={int(k):[] for k in fs}
    with open(x+'tracks.csv') as src:
        next(src)
        for row in src:
            if s=='highD':
                g=row.split(',',8)
                k=int(g[0])
                if k not in keep: continue
                u,v,l,w,dx,dy=map(float,g[2:8]);u+=l/2;v+=w/2
            else:
                g=row.split(',',11)
                k=int(g[2])
                if k not in keep: continue
                u,v,_,w,l,dx,dy=map(float,g[4:11])
            grouped[k].append((int(g[1]),u,v,l,dx,dy))
    eligible=0
    starts=[]
    for k,rows in grouped.items():
        if len(rows)<2:continue
        n=np.array(sorted(rows))
        ids=n[:,0].astype(int);z=n[:,1:3];v=n[:,4:]
        hist=meta.loc[ids,'initialFrame'].values<=k-19
        movable=hist & (np.linalg.norm(v,axis=1)>2) & (n[:,3]<7) & meta.loc[ids,'class'].str.lower().eq('car').values
        if not movable.any():continue
        dv=v[:,None]-v[None];dp=z[:,None]-z[None];d=np.linalg.norm(dp,axis=-1)
        t=np.clip(-(dp*dv).sum(-1)/np.maximum(1e-6,(dv**2).sum(-1)),0,3)
        score=np.linalg.norm(dp+t[...,None]*dv,axis=2)+.1*d
        score[~hist[None,:]|~movable[:,None]|(d<2)|(d>60)]=np.inf
        if not np.isfinite(score).any():continue
        e=score.min(1).argmin()
        eligible+=1
        others=np.argsort(d[e],kind='stable')[1:6];others=others[d[e,others]<=60]
        if not hist[others].all() or (meta.loc[ids[others],'finalFrame']<k+75).any(): continue
        starts.append((int(ids[e]),k))
    known=a[(a.ds==s)&(a.r==r)]
    s0=set(zip(known.e,known.f))
    print(s,r,len(fs),eligible,len(starts),len(s0),len(s0^set(starts)),flush=True)
    return dict(dataset=s,r=r,group=part,location=loc,scheduled=len(fs),eligible=eligible,complete=len(starts),archived=len(s0),mismatch=len(s0^set(starts)))
items=[]
for z in f.query('part in ["site","extra"]').itertuples():
    items.append(check(z.dataset,z.r,z.part,z.location,z.duration))
u=pd.DataFrame(items);u.to_csv(out/'cohorts.csv',index=False)
print(u.groupby('group')[['scheduled','eligible','complete','archived','mismatch']].sum().to_string())
assert not u.mismatch.any()
