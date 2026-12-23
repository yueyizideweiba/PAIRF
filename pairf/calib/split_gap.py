"""Single-pair, one-sided minimum-gap calibration. Run from risk_avoidability."""
from pathlib import Path
import os,sys,ctypes,subprocess,tempfile,math
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PAIR_FROZEN_AXES']='1'
here=Path(__file__).resolve().parent
root=Path.cwd()
paper=root/'revision/决策解析版'
weights=paper/'crash/deepaccident'
sys.path[:0]=[str(weights),str(root/'revision/triad'),str(root),str(root.parent)]
import pandas as pd,numpy as np,shapely as sh,torch
from scipy.spatial import cKDTree
from scipy.special import expit,softmax
from types import SimpleNamespace
from road_fit import MapQTP,features
from experiments.solver.path_contact import inputs,draws,ref
import maneuver as m
from multiprocessing import get_context

DOM=('inD','rounD','highD','exiD')
cal={(d,r) for d in DOM for r in ((12,13) if d=='highD' else (10,11))}
def split():
    split={}
    for d in DOM:
        off=int(d=='highD')
        for i in range(2 if d=='rounD' else 0,10):
            split[d,i+off]='train' if i<6 else 'val' if i<8 else 'logit'
    for t in sorted(cal):
        assert t not in split
        split[t]='cal'
    for set_name in ['main','extra']:
        data=pd.read_csv(paper/'audit/method/inputs'/f'{set_name}.csv.gz',usecols=['recording','site']).drop_duplicates()
        for name,site in data[['recording','site']].values:
            d,r=name.split('_')
            assert (d,int(r)) not in split
            split[d,int(r)]='extra' if set_name=='extra' else 'site' if site else 'main'
    return split

def read(ds,r):
    src=root/'highD_inD_exiD_rounD'/(ds+'-dataset')
    high=ds=='highD'
    if high:src/='highD-dataset-v1.0'
    folder=src/'data'
    meta=pd.read_csv(folder/f'{r:02}_recordingMeta.csv').iloc[0]
    assert meta.frameRate==25
    types=pd.read_csv(folder/f'{r:02}_tracksMeta.csv').set_index('id' if high else 'trackId')['class'].str.lower()
    df=pd.read_csv(folder/f'{r:02}_tracks.csv',usecols=range(8 if high else 11))
    if high:
        df['length']=df.width
        df['width']=df.height
        df['yaw']=np.arctan2(df.xVelocity,df.yVelocity)
        df['xCenter']=df.x+df.length/2
        df['yCenter']=df.y+df.width/2
        df['trackId']=df.id
    else:df['yaw']=np.pi/2-np.deg2rad(df.heading)
    cols=['xCenter','yCenter','yaw','width','length','xVelocity','yVelocity']
    a=df[cols].to_numpy(float);id=df.trackId.to_numpy();f=df.frame.to_numpy()
    assert ((np.diff(id)!=0)|(np.diff(f)==1)).all()
    assert len(np.unique(id))==len(types)==1+(np.diff(id)!=0).sum()
    return a,id,f,types,int(meta.locationId)

def screen(ds,r,extended=False):
    a,id,f,types,loc=read(ds,r)
    motor=types.index[types.isin(['car','van','truck','truck_bus','bus'])]
    car=types.index[types.eq('car')]
    n=np.arange(19,len(a)-75)
    n=n[(f[n]%5==0)&(id[n-19]==id[n+75])&np.isin(id[n],motor)]
    n=n[np.linalg.norm(a[n,5:],axis=1)>.5]
    area=m.surface(ds,r);sh.prepare(area)
    n=n[sh.intersects_xy(area,*a[n,:2].T)]
    sub=np.flatnonzero(f%5==0)
    def coords(k):return np.column_stack((a[k,:2],f[k]*1000.))
    tree=cKDTree(coords(sub))
    # All same-frame ego candidates within 60 m, without an ego-future condition.
    eligible=sub[np.isin(id[sub],car)&(a[sub,4]<7)&(np.linalg.norm(a[sub,5:],axis=1)>2)]
    eligible=eligible[sh.intersects_xy(area,*a[eligible,:2].T)]
    coo=cKDTree(coords(n)).sparse_distance_matrix(cKDTree(coords(eligible)),60.,output_type='coo_matrix')
    o,e=n[coo.row],eligible[coo.col]
    dp=a[e,:2]-a[o,:2];dv=a[e,5:]-a[o,5:]
    t=np.clip(-(dp*dv).sum(1)/(dv*dv).sum(1).clip(1e-10),0,3)
    d=np.linalg.norm(dp+t[:,None]*dv,axis=1)
    ok=(d<=12)&(id[e]!=id[o])
    if ds=='highD':ok&=(a[e,5:]*a[o,5:]).sum(1)>0
    o,e,d=o[ok],e[ok],d[ok]
    ix=np.lexsort((id[e],d,f[o],id[o]))
    ix=ix[np.r_[True,np.diff(id[o[ix]])!=0]]
    o,e,d=o[ix],e[ix],d[ix]
    assert len(o)>0 and (f[o]==f[e]).all() and len(o)==len(np.unique(id[o]))
    assert (id[o-19]==id[o+75]).all()
    history=a[o[:,None]+np.arange(-19,1)]
    dist,near=tree.query(coords(o),k=5,distance_upper_bound=60.)
    assert (sub[near[:,0]]==o).all()
    nb=a[sub[near[:,1:].clip(max=len(sub)-1)]].copy();nb[np.isinf(dist[:,1:])]=np.nan
    x,probes,R,pos,v=features(history,np.ones((len(o),20),bool),nb,ds,area)
    targets=a[o[:,None]+np.arange(1,76),:3]
    info=pd.DataFrame(dict(dataset=ds,r=r,loc=loc,f=f[o],o=id[o],e=id[e],cv_min_dist=d))
    result=info,area,x,probes,R,pos,v,a[e],a[o],targets
    if extended:return (*result,(a,id,f,o,sub[near[:,1:].clip(max=len(sub)-1)],np.isfinite(dist[:,1:])))
    return result

def predict(x,maps,v):
    with torch.inference_mode():
        return [v.numpy().astype(float) for v in net(*[torch.as_tensor(a,dtype=torch.float32) for a in (x,maps,v)])]

def assemble(area,R,pos,mu,sigma,cls,miss):
    xy=mu@R[:,None].swapaxes(-1,-2)+pos[:,None,None]
    cv=(R[:,None,None]*(sigma[...,None,:]/1.644854)**2)@R[:,None,None].swapaxes(-1,-2)
    cv=cv[...,[0,0,1],[0,1,1]]
    ok=sh.covers(area,sh.linestrings(np.concatenate([np.broadcast_to(pos[:,None,None],xy[:,:,:1].shape),xy],axis=2)))
    p0=softmax(cls,axis=1)
    prob=p0*np.where(ok.any(1)[:,None],ok,True)
    ratio=expit(miss)[:,None]
    prob=np.column_stack([prob/prob.sum(1)[:,None]*(1-ratio),ratio])
    return zip(xy,cv,prob)

def states(rows):
    return [SimpleNamespace(position=u[:2],yaw=u[2],dimensions=np.r_[u[3],1.,u[4]],velocity=u[5:]) for u in rows]

def evaluate(s):
    s=np.ascontiguousarray(s,dtype='f')
    assert s.shape[1:]==(9,75,16)
    gaps=np.empty((len(s),9,256),dtype='d')
    fn(9*len(s),s.ctypes.data,z.ctypes.data,gaps.ctypes.data)
    assert np.isfinite(gaps).all()
    weights=s[:,:,0,11].astype(float)
    weights/=weights.sum(1,keepdims=True)
    F=lambda d:(weights*(gaps<=d).mean(2)).sum(1)
    # Cross-check both the exact contact and the widened contact with the independent CPU solver.
    for d in [0.,.30]:
        w=s[:2,None].copy();w[...,7:11]+=d
        check=ref(w)[1][:,0,-1]
        np.testing.assert_allclose(check,F(d)[:2],atol=3e-7)
    q=gaps.reshape(len(s),-1)
    ii=np.arange(len(s))[:,None]
    rank=np.argsort(q,axis=1)
    cw=np.cumsum(weights[ii,rank//256]/256,axis=1)
    L=q[np.arange(len(s)),rank[np.arange(len(s)),(cw>=.05).argmax(1)]]
    for d in [0.,.30]:np.testing.assert_array_equal(L<=d,F(d)>=.05)
    return pd.DataFrame(dict(L=L,w0=F(0),w30=F(.3)))

def oracle(ego,obs,gt):
    # Only the label uses observed future positions and headings. The ego path stays fixed.
    h=np.arctan2(*ego[:,5:].T)[:,None];a=gt[:,:,2]
    diff=gt[:,:,:2]-ego[:,None,:2]-np.arange(1,76)[None,:,None]*.04*ego[:,None,5:]
    co=np.abs(np.cos(a-h));si=np.abs(np.sin(a-h))
    def sep(b,u,v):
        fw=np.sin(b)*diff[:,:,0]+np.cos(b)*diff[:,:,1]
        lat=np.cos(b)*diff[:,:,0]-np.sin(b)*diff[:,:,1]
        x=np.abs(fw)-.5*(u[:,4,None]+co*v[:,4,None]+si*v[:,3,None])
        y=np.abs(lat)-.5*(u[:,3,None]+si*v[:,4,None]+co*v[:,3,None])
        return np.maximum(x,y)
    return np.maximum(sep(h,ego,obs),sep(a,obs,ego)).min(1)

def setup(lib):
    global net,z,fn
    net=MapQTP()
    net.load_state_dict(torch.load(weights/'map37.pt',map_location='cpu',weights_only=True))
    net.eval()
    z=np.ascontiguousarray(draws(256).T,dtype='d')
    fn=ctypes.CDLL(str(lib)).mins
    fn.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
    fn.restype=None

def run(row):
    ds,r,part=row
    info,area,x,probes,R,pos,v,ego,obs,gt=screen(ds,r)
    outputs=predict(x,probes,v)
    proposals=list(assemble(area,R,pos,*outputs))
    frames=[]
    for j in range(0,len(x),96):
        sl=slice(j,j+96)
        es,os=states(ego[sl]),states(obs[sl])
        s,_=inputs(es,os,proposals[sl])
        frames.append(evaluate(s[:,0]))
        if j==0:
            parts=[(e,o,p,g,0) for e,o,p,g in zip(es[:3],os[:3],proposals[:3],gt[:3])]
            q,true=m.transformed(parts,m.poses(es[:3]),np.arange(len(parts)))
            np.testing.assert_allclose(true[:,0],oracle(ego[:3],obs[:3],gt[:3]),atol=1e-6)
            np.testing.assert_allclose(q[:,0],s[:3,0],atol=5e-6)
    info=pd.concat([info,pd.concat(frames,ignore_index=True)],axis=1)
    info['truth']=oracle(ego,obs,gt);info['score']=np.maximum(0,info.L-info.truth)
    info['part']=part
    print(ds,r,part,len(info),flush=True)
    return info

def main():
    jobs=split()
    cols='dataset r part'.split()
    table=pd.DataFrame([(*k,u) for k,u in jobs.items()],columns=cols)
    table.to_csv(here/'recordings.csv',index=False)
    tasks=[(d,r,p) for (d,r),p in jobs.items() if p in ['cal','main','site','extra']]
    with tempfile.TemporaryDirectory() as t:
        lib=Path(t)/'gap256.so'
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-march=native','-fopenmp-simd','-fPIC','-shared',str(here/'gap256.cpp'),'-o',str(lib)],check=True)
        with get_context('fork').Pool(int(os.environ.get('PAIR_WORKERS','3')),initializer=setup,initargs=[lib]) as pool:
            for group in ('cal','main','site','extra'):
                rows=pool.map(run,[q for q in tasks if q[-1]==group],chunksize=1)
                df=pd.concat(rows,ignore_index=True)
                assert not df.duplicated(['dataset','r','o']).any()
                df.to_csv(here/f'{group}.csv.gz',index=False,compression={'method':'gzip','mtime':0})

if __name__=='__main__':main()
