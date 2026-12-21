"""Build identical motion and map features for fitting, logged inference and simulation."""
import os
from recheck import *
from scipy.spatial import cKDTree
root=out.parent/'arrays'
root.mkdir(exist_ok=True)
DOM=('inD','rounD','highD','exiD')
def features(past,valid,neighbors,domain,area):
    # past/neighbor = x,y,yaw,width,length,vx,vy. Missing histories use a mask.
    pos=past[:,-1,:2];vel=past[:,-1,5:7];v=np.linalg.norm(vel,axis=-1)
    yaw=np.where(v>.25,np.arctan2(*vel.T),past[:,-1,2])
    c,s=np.cos(yaw),np.sin(yaw)
    R=np.stack([s,c,c,-s],1).reshape(-1,2,2)
    dv=(past[:,:,5:7]-vel[:,None])@R
    dx=(past[:,:,:2]-pos[:,None]+np.arange(19,-1,-1)[None,:,None]*.04*vel[:,None])@R
    a=-dv[:,[17,14,9,0]]/np.array([.08,.2,.4,.76])[None,:,None]
    mask=valid[:,[17,14,9,0]]
    a=np.clip(a*mask[...,None],-6,6)
    delta=past[:,:,2]-yaw[:,None]
    hist=np.concatenate([4*dx,dv,np.sin(delta[...,None])*6,valid[...,None]],-1)*valid[...,None]
    nb=np.concatenate([(neighbors[:,:,:2]-pos[:,None])@R/20,(neighbors[:,:,5:7]-vel[:,None])@R/10],-1)
    nb*=np.isfinite(neighbors[:,:,:1])
    nb=np.nan_to_num(nb).clip(-3,3)
    x=np.column_stack([hist.reshape(len(v),-1).clip(-5,5),a.reshape(len(v),-1),v/15,past[:,-1,3:5]/4,np.eye(4)[np.full(len(v),DOM.index(domain))],nb.reshape(len(v),-1)])
    # Drivable probes measured before decoding; 8 forward distances, 15 lateral offsets.
    dist=np.maximum(4,v)[:,None,None]*np.linspace(0,3.5,8)[None,:,None]
    u=np.stack(np.broadcast_arrays(dist,np.array([-16,-12,-9,-6,-4,-2,-1,0,1,2,4,6,9,12,16])[None,None]),-1)
    # Avoid cos(pi/2) roundoff flipping binary samples exactly on a road edge.
    # Use the archived convention when rebuilding the published weights and tables.
    axes=R if os.environ.get('PAIR_FROZEN_AXES')=='1' else np.where(abs(R)<np.finfo(float).eps,0.,R)
    probes=pos[:,None]+u.reshape(len(x),-1,2)@axes.transpose(0,2,1)
    sh.prepare(area)
    road=sh.intersects_xy(area,*np.moveaxis(probes,-1,0))
    assert np.isfinite(x).all()
    return x.astype('f'),road.astype('f'),R,pos,v
def build(job):
    ds,r,part=job
    dest=root/f'{part}_{ds}_{r}.npz'
    if dest.exists():return
    df,cl,_=raw(ds,r)
    a=df.to_numpy();id,f=map(lambda j:df.index.get_level_values(j).values,[0,1])
    assert ((np.diff(id)!=0)|(np.diff(f)==1)).all()
    if part=='test':
        file=tmp/f'{ds}_{r}'
        if not file.exists():file=site/file.name
        _,_,rows=pickle.loads(file.read_bytes())
        ids=[(o.track_id,t['frame']) for e,t,p in rows for _,o,*_ in p]
        i=df.index.get_indexer(ids)
        assert min(i)>=0 and np.all(id[i]==id[i+75])
    else:
        rng=np.random.default_rng(137+1000*DOM.index(ds)+r)
        potential=np.flatnonzero((id[:-75]==id[75:])&(f[:-75]%5==0))
        weight=np.where(np.linalg.norm(a[potential,5:],axis=1)<.5,.1,1.)
        i=np.sort(rng.choice(potential,min(len(potential),8000 if part=='train' else 2200),replace=False,p=weight/weight.sum()))
    j=i[:,None]+np.arange(-19,1)
    valid=(j>=0)&(id[j]==id[i,None])
    past=a[j]
    # kNN in a frame-exact index (no future states).
    def loc(ix):return np.column_stack([a[ix,:2],f[ix]*1000.])
    sub=np.flatnonzero(np.isin(f,np.unique(f[i])))
    dist,near=cKDTree(loc(sub)).query(loc(i),k=5,distance_upper_bound=60.)
    nb=a[sub[np.minimum(near[:,1:],len(sub)-1)]]
    nb[np.isinf(dist[:,1:])]=np.nan
    x,m,R,pos,v=features(past,valid,nb,ds,surface(ds,r))
    gt=(a[i[:,None]+np.arange(5,76,5),:2]-pos[:,None])@R
    np.savez(dest,x=x,m=m,R=R,pos=pos,v=v.astype('f'),gt=gt.astype('f'),ids=np.stack([id[i],f[i]],1))
    print(dest.name,len(i),flush=True)
if __name__=='__main__':
    train=[(ds,r+int(ds=='highD'),part) for part,indices in [('train',range(6)),('val',range(6,8)),('cal',range(8,10))] for r in indices for ds in DOM if not (ds=="rounD" and r<2)]
    test=[(f.name.split('_')[0],int(f.name.split('_')[1]),'test') for f in [*sorted(site.glob('*_*')),*sorted(tmp.glob('*_*'))]]
    assert set(t[:2] for t in train).isdisjoint(t[:2] for t in test)
    with Pool(5) as pool:pool.map(build,train+test,chunksize=1)
