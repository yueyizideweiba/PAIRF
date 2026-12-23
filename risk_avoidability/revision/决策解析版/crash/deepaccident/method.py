"""Factual-history input and fixed-neighbour PAIRF action comparison."""
import numpy as np,shapely as sh,torch,ctypes,os
from functools import lru_cache
from pathlib import Path
from scipy.special import ndtri
from scipy.stats import qmc
from road_fit import MapQTP,features
from surface import local,corners,supported
ACTIONS=np.array([(b,l) for b in [0.,2.,4.,6.] for l in [0.,-1.8,1.8,-3.5,3.5]])
DELAYS=np.array([.7,1.1])
K=75
TIMES=np.arange(1,K+1)/25.
MOTOR=('car','van','truck','bus','motorcycle')
@lru_cache(1)
def network():
    model=MapQTP()
    model.load_state_dict(torch.load('map37.pt',map_location='cpu',weights_only=True))
    return model.eval()
@lru_cache(1)
def cpp():
    r=ctypes.CDLL(str(Path(os.environ.get('PAIRF_GAP','gap.so')).resolve())).paired
    r.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*8
    r.restype=None
    return r
def vehicle_paths(s,clock=TIMES):
    x,y,yaw,L,W,v=s
    # CARLA handedness, l>0 here turns to the driver's right
    b,l=ACTIONS.T
    lo,hi=np.maximum(0,clock[None,:]-DELAYS[:,None]),clock[None,:]-DELAYS[:,None]
    rise=b[:,None]/20.
    def straight(t):
        t=np.minimum(t,np.where(rise>0,np.where(v<=10*rise*rise,np.sqrt(v/10.),
                rise+(v-10*rise*rise)/np.maximum(b[:,None],1e-10)),np.inf))
        q=np.minimum(t,rise);z=t-q
        return v*t-(10/3.)*q**3-10*q*q*z-.5*b[:,None]*z**2
    S=max(.001,2.*v)
    amp=np.sign(l)*np.minimum(.32,(S/np.pi)*np.minimum(.12,np.abs(l)/max(1e-4,v*v)))
    def theta(t):return amp[:,None]*np.sin(np.pi*np.minimum(1.,straight(t)/S))**2
    result=[]
    for delay,ts in zip(DELAYS,lo):
        s=straight(ts[None])
        ds=np.diff(s,axis=1,prepend=0.)
        rot=theta(ts[None])
        heading=yaw+.5*(rot+np.roll(rot,1,axis=1))
        heading[:,0]=yaw+.5*rot[:,0]
        dx=v*np.minimum(delay,clock)*np.cos(yaw)+(ds*np.cos(heading)).cumsum(1)
        dy=v*np.minimum(delay,clock)*np.sin(yaw)+(ds*np.sin(heading)).cumsum(1)
        result.append(np.stack([x+dx,y+dy,yaw+rot],-1))
    return np.stack(result)
def histories(hist,eid):
    # Last 0.76 s only. Derive velocities from backward position differences.
    f=hist.f.max()
    curr=hist[hist.f==f].copy().set_index('id',drop=False)
    ego=curr.loc[eid]
    curr['d']=np.hypot(curr.x-ego.x,curr.y-ego.y)
    curr=curr[(curr.d<60)&((curr.z-ego.z).abs()<=2.5+.15*curr.d)].sort_values('d')
    ids=curr.id.values
    assert ids[0]==eid
    h=np.full((10,len(ids),5),np.nan)
    for n in range(10):
        v=hist[hist.f==f-9+n].set_index('id')
        h[n]=v.reindex(ids)[['x','y','yaw','W','L']].values
    valid=np.isfinite(h[...,0])
    velocity=np.diff(h[...,:2],axis=0)*10
    velocity=np.where(np.isfinite(velocity),velocity,0.)
    velocity=np.clip(velocity,-40,40)
    h=h[1:];valid=valid[1:]
    h=np.where(np.isfinite(h),h,h[-1:])
    h[:,:,2]=np.unwrap(np.pi/2-h[:,:,2],axis=0)
    h=np.concatenate([h,velocity],axis=2)
    t=8+np.arange(-19,1)*.4
    lower,upper=np.floor(t).astype(int),np.ceil(t).astype(int)
    v=h[lower]+(h[upper]-h[lower])*(t-lower)[:,None,None]
    ok=valid[lower]&valid[upper]
    return curr,v.transpose(1,0,2),ok.T
@torch.inference_mode()
def forecast(h,valid,tab,area,mode):
    pos=h[1:,-1,:2]
    time=np.arange(1,16)*.2
    top=tab.iloc[1:]
    yaw=top.yaw.values
    iscar=top.cls.isin(MOTOR).values
    speed=np.linalg.norm(h[1:,-1,5:],axis=1)
    near=np.full((len(pos),4,7),np.nan)
    for j,c in enumerate(pos):
        dist=np.linalg.norm(h[:,-1,:2]-c,axis=1);dist[j+1]=np.inf
        a=np.argsort(dist)[:4];a=a[dist[a]<60.]
        near[j,:len(a)]=h[a,-1]
    x,m,R,_,v=features(h[1:],valid[1:],near,'inD',area)
    x[:,131:135]=0.
    med,width,score,raw=network()(*[torch.as_tensor(a,dtype=torch.float32) for a in (x,m,v)])
    pred=med.numpy()@R[:,None].swapaxes(-1,-2)+pos[:,None,None]
    p=torch.sigmoid(raw[:,None]).numpy().astype(float)
    probs=score.softmax(1).numpy().astype(float)
    copy=np.broadcast_to(pos[:,None,None],pred[:,:,:1].shape)
    lines=sh.linestrings(np.concatenate([copy,pred],axis=2))
    onroad=sh.intersects_xy(area,*pos.T)&(speed>.5)&iscar
    good=sh.covers(area,lines)
    probs=np.where((onroad&good.any(1))[:,None],probs*good,probs)
    probs/=probs.sum(1,keepdims=True)
    probs=np.c_[probs*(1.-p),p]
    cv=pos[:,None]+h[1:,-1,None,5:]*time[None,:,None]
    pred=np.concatenate([pred,cv[:,None]],1)
    sig=width.numpy()/1.644854
    matrices=np.einsum('nai,nkti,nbi->nktab',R,sig,R)
    matrices=np.concatenate([matrices,np.broadcast_to(np.eye(2)*time[:,None,None]**2,(len(pos),1,15,2,2))],1)
    # Vehicles with no usable history, pedestrians and bicycles: kinematic fallback.
    fixed=(~iscar)|(valid[1:].sum(1)<5)|(speed<.25)
    if mode=='cv':fixed[:]=True
    probs[fixed]=0;probs[fixed,-1]=1
    matrices[fixed,-1]=0
    def dense(a,prefix):
        a=np.concatenate((prefix,a),2)
        t=TIMES/.2
        lo,hi=np.floor(t).astype(int),np.ceil(t).astype(int)
        z=(t-lo).reshape((1,1,-1)+(1,)*(a.ndim-3))
        return a[:,:,lo]*(1-z)+a[:,:,hi]*z
    p0=np.broadcast_to(pos[:,None,None],pred[:,:,:1].shape)
    return dense(pred,p0),dense(matrices,np.zeros_like(matrices[:,:,:1])),probs,np.c_[top.L,top.W,yaw]
def predict(history,eid,town,seed=37,M=256):
    tab,h,valid=histories(history,eid)
    e=tab.iloc[0]
    assert valid[0,-4:].all()
    s=np.array([e.x,e.y,e.yaw,e.L,e.W,np.linalg.norm(h[0,-1,5:])])
    area=local(town,e.x,e.y,e.z)
    paths=vehicle_paths(s)
    ok=supported(area,corners(paths[...,:2],paths[...,2],e.L,e.W)).all(-1)
    ok&=supported(area,corners(s[:2],s[2],e.L,e.W)[None])[0]
    both=ok.all(0)
    pred={}
    draws=ndtri(qmc.Sobol(d=2,scramble=True,seed=seed).random_base2(int(np.log2(M))))
    assert len(draws)==M
    N=len(h)-1
    for mode in ['network','cv']:
        mu,S,pi,dims=forecast(h,valid,tab,area,mode)
        if mode=='cv':
            # Identical straight-line prediction, no Sobol perturbation.
            mu,S,pi=mu[:,-1:],S[:,-1:],pi[:,-1:]
        scores=[]
        for i,path in enumerate(paths):
            a=np.concatenate([path[...,:2],np.cos(path[...,2:]),np.sin(path[...,2:]),np.broadcast_to(s[3:5]*.5,path[...,:2].shape)],-1)
            dst=np.zeros((N,len(ACTIONS),4))
            args=[np.ascontiguousarray(x,dtype=np.float64) for x in (mu,S,pi,draws,dims,a,dst)]+[np.ascontiguousarray(both,dtype=np.int32)]
            cpp()(N,pi.shape[1],M if mode=='network' else 1,K,len(ACTIONS),*[x.ctypes.data for x in args])
            scores.append(dst.copy())
        scores=np.asarray(scores)
        contact=1.-(1.-scores[...,:2]).prod(1)
        risk=contact.max(0).mean(-1)
        H=scores[...,2:].max((0,1)).mean(-1)
        assert np.all(risk+1e-7>=H)
        pred[mode]=(risk,H)
    return s,area,both,paths,pred
def choose(valid,risk,H,method):
    b,l=ACTIONS.T
    if method=='hold':return 0
    if method=='brake':valid=valid&(l==0)
    if method=='steer':valid=valid&(b==0)
    if not valid.any():return -1
    if risk[0]<=.05 and valid[0]:return 0
    idx=valid&(risk<=.05)&(b<=2)&(np.abs(l)<=1.8)
    if not idx.any():idx=valid&(risk<=max(.05,risk[valid].min()+(.02 if risk[valid].min()>.05 else 0.)))
    c=.008*((b/6.)**2+np.select([l==0,abs(l)<2],[0.,.25],1.))
    def best(q,mask):return np.lexsort((np.arange(len(q)),b*b+l*l,np.where(mask,q,np.inf)))[0]
    ref=best(risk+c,idx)
    if method=='direct':return ref
    return best(risk+H+c,idx&(risk<=risk[ref]))
