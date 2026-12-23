"""Regenerate matched vehicle and target inputs, then compare frozen and upgraded predictors."""
from prepare import *
from evaluate import predict,model,softmax,expit
from zipfile import ZipFile
from types import SimpleNamespace
import io
here=Path(__file__).resolve().parent
sys.path[0:0]=[str(Path.cwd()/'revision/triad'),str(Path.cwd()),str(Path.cwd().parent),str(here.parent/'physics')]
import maneuver as m
from capability import plan
from experiments.solver.path_contact import quadrature
from sklearn.metrics import average_precision_score
cache=root.parent/'replay'
dims={'pedestrian':(.6,.6),'bicycle':(.7,1.8),'motorcycle':(.8,2.)}
def cases():
    with ZipFile('revision/多场景验证版/PAIRF_实验与复现.zip') as z:
        def read(f):
            return pd.read_csv(io.BytesIO(z.read(f)),compression='gzip')
        a=read('field20/study/actions3.csv.gz')
        e=pd.concat([read(f) for f in sorted(z.namelist()) if f.startswith('field20/study/v3/') and f.endswith('.rep.gz')])
    return pd.concat([a.assign(group=np.where(a.site,'site','primary')),e.assign(group='extra')],ignore_index=True)
def assemble(job):
    ds,r=job; dest=cache/f'{ds}_{r}.npz'
    if dest.exists():return
    t=orig[(orig.ds==ds)&(orig.r==r)].iloc[::20]
    df,cl,_=raw(ds,r)
    a=df.to_numpy();id,f=[df.index.get_level_values(j).values for j in (0,1)]
    assert ((np.diff(id)!=0)|(np.diff(f)==1)).all()
    e=df.index.get_indexer(pd.MultiIndex.from_arrays([t.e,t.f])); assert min(e)>=0
    def loc(ix):return np.column_stack([a[ix,:2],f[ix]*1000.])
    sub=np.flatnonzero(np.isin(f,np.unique(f[e])))
    dist,near=cKDTree(loc(sub)).query(loc(e),k=6,distance_upper_bound=60.)
    idx,k=np.where(np.isfinite(dist[:,1:]))
    i=sub[near[idx,k+1]]
    assert len(np.unique(idx))==len(t) and np.all(id[i]!=id[e[idx]])
    assert np.all(i+75<len(a)) and np.all(id[i]==id[i+75]),(ds,r,(id[i]!=id[i+75]).sum())
    x,road,R,pos,v,social,direction=encode(ds,r,a,id,f,i)
    gate=(v>.5)&~cl.loc[id[i]].isin(dims).to_numpy()&sh.intersects_xy(geometry(ds,r)[0],*pos.T)
    def fix(j):
        state=a[j].copy()
        for n in np.flatnonzero((state[:,3:5]<=0).any(1)):
            state[n,3:5]=dims[cl.loc[id[j[n]]]]
        return state
    np.savez(dest,x=x,m=road,R=R,pos=pos,v=v.astype('f'),social=social.astype('f'),direction=direction,
        eg=fix(e),target=fix(i),idx=idx,gate=gate,gt=a[i[:,None]+np.arange(1,76),:3],ids=id[i])
    print(ds,r,len(t),len(i),flush=True)
def state(rows):
    return [SimpleNamespace(position=u[:2],velocity=u[5:],yaw=u[2],dimensions=(u[3],1,u[4])) for u in rows]

def calculate(ds,r,t,mode,seed=37):
    a=dict(np.load(cache/f'{ds}_{r}.npz'))
    es,obs=state(a['eg']),state(a['target'])
    area=geometry(ds,r)[0];sh.prepare(area)
    _,xy,d,l,u,ok,p=predict(a,area,mode,seed)
    p[~a['gate'],:-1]=(softmax(l,axis=1)*(1-expit(u[:,None])))[~a['gate']]
    R=a['R']
    cov=(R[:,None,None]*(d[...,None,:]/1.644854)**2)@R[:,None,None].swapaxes(-1,-2)
    preds=list(zip(xy,cov[..., [0,0,1],[0,1,1]],p))
    idx=a['idx']
    result=[]
    for lo in range(0,len(es),24):
        eg=es[lo:lo+24]
        ix=np.flatnonzero((idx>=lo)&(idx<lo+len(eg)))
        parts=[(es[idx[k]],obs[k],preds[k],a['gt'][k],0) for k in ix]
        pose=m.poses(eg)
        q,sat=m.transformed(parts,pose,idx[ix]-lo)
        cuts=np.flatnonzero(np.r_[True,np.diff(idx[ix])!=0])
        hit=sat.reshape(-1,2,20)<=0
        now=dict(hit=np.logical_or.reduceat(hit,cuts,axis=0).any(1),new=np.logical_or.reduceat(hit&~hit[:,:,:1],cuts,axis=0).any(1))
        for s in ['','p']:
            if s:
                q[...,7:11]+=.30;q[...,12:15]+=.30
            z,h=[a[...,0].clip(0,1).reshape(-1,2,20) for a in quadrature(q,[[0.,0.]],256,transitions=True)]
            now['w'+s]=(1-np.multiply.reduceat(1-z,cuts,axis=0)).max(1)
            now['h'+s]=np.maximum.reduceat(h,cuts,axis=0).max(1)
        result.append(pd.DataFrame({k:v.ravel() for k,v in now.items()}))
    z=pd.concat(result,ignore_index=True)
    for key in ['ds','r','e','f','action','road','group']:z[key]=t[key].values
    z['speed']=np.repeat(np.linalg.norm(a['eg'][:,5:],axis=-1),20)
    print(mode,ds,r,len(es),*((z[k].values!=t[k].values).sum() for k in ['hit','new']), *((round(abs(z[k].values-t[k].values).max(),6)) for k in ['w','wp','h','hp']),flush=True)
    return z

if __name__=='__main__':
    cache.mkdir(exist_ok=True,parents=True)
    orig=cases()
    jobs=sorted(orig.groupby(['ds','r']).groups)
    assert len(jobs)==78
    if 'prepare' in sys.argv:
        with Pool(4) as pool:
            for res in pool.imap_unordered(assemble,jobs,chunksize=1):pass
    else:
        for mode in (sys.argv[1:] or ['map','axis']):
            path=cache/(mode+'_scores')
            path.mkdir(exist_ok=True)
            for (ds,r),t in orig.groupby(['ds','r']):
                f=path/f'{ds}_{r}.csv.gz'
                if not f.exists():
                    z=calculate(ds,r,t,mode)
                    z.to_csv(f,index=False)
            z=pd.concat([pd.read_csv(p) for p in sorted(path.glob('*.csv.gz'))],ignore_index=True)
            keys=['ds','r','e','f','action']
            assert len(z)==len(orig)
            z=z.set_index(keys).loc[pd.MultiIndex.from_frame(orig[keys])].reset_index()
            for k in ['hit','new','road']:np.testing.assert_array_equal(z[k],orig[k])
            if mode=='map':
                for k in ['w','wp','h','hp']:
                    print(k,abs(z[k]-orig[k]).describe(),flush=True)
            z.to_csv(here/f'replay_{mode}37.csv.gz',index=False,compression={'method':'gzip','mtime':0})
