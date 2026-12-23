"""Town05 decision service. Reads an initial route and a moving 0.8 s observation window.
All CARLA geometry stays in native metres. Reflect y only at the neural interface.
"""
from pathlib import Path
import sys,json,time
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax,expit
import shapely as sh
from layout import axis,coord
from check import roads
from planner import separation,taper
from traffic import BASE
from capability_local import check_limits
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'predict'))
from train import Interaction,torch
from road_data import features
np.seterr(invalid='raise')
def startup():
    net=Interaction('axis')
    net.load_state_dict(torch.load(root.parent/'predict/axis37.pt',map_location='cpu',weights_only=True))
    net.eval()
    area=sh.transform(roads('Town05'),lambda a:a*[1.,-1.])
    sh.prepare(area)
    strips=[]
    for a in np.load('Town05_lanes.npz').values():
        l,r=a.reshape(2,-1,2); r=r[::-1]
        z=(l+r)*[.5,-.5]; u=np.gradient(z,axis=0)
        w=np.linalg.norm(l-r,axis=-1)
        ok=(w>1.5)&(w<12)&(np.linalg.norm(u,axis=-1)>.001)
        strips.append(np.c_[z,u/np.maximum(np.linalg.norm(u,axis=-1,keepdims=True),1.e-7),w][ok][::8])
    lines=np.concatenate(strips)
    return net,area,lines,cKDTree(lines[:,:2])
@torch.inference_mode()
def progress(history):
    # Interpolate completed CARLA frames at the training rate; no forward extrapolation.
    xyz=np.stack([z[2] for z in history])
    vel=np.stack([z[3] for z in history])
    xyz[:,:,2]=np.unwrap(xyz[:,:,2],axis=0)
    a=np.concatenate([xyz,np.broadcast_to([2.164,BASE],xyz[:,:,:2].shape),vel],2)*[1,-1,-1,1,1,1,-1]
    # The encoder measures headings from the y axis. Reflect and convert before interpolating.
    a[...,2] = np.pi/2 - a[...,2]
    f=16-np.arange(19,-1,-1)*.8
    k=f.astype(int);w=(f-k)[:,None,None]
    a=((1-w)*a[k]+w*a[np.minimum(k+1,16)]).transpose(1,0,2)
    p=a[:,-1,:2]
    ds=np.linalg.norm(p[1:,None]-p[None],axis=2)
    ds[np.arange(len(ds)),np.arange(1,len(p))]=np.inf
    ix=np.argsort(ds,axis=1)[:,:4];ok=np.take_along_axis(ds,ix,axis=1)<60
    nb=a[ix,-1].copy();nb[~ok]=np.nan
    x,m,R,pos,v=features(a[1:],np.ones((len(ds),20),bool),nb,'inD',area)
    x[:,131:135]=.25  # Unknown origin: average domain indicator, constant across scenes.
    obs=a[:,[0,4,9,14,19]]
    other=obs[ix];delta=other-obs[1:,None]
    social=np.concatenate([delta[...,:2]@R[:,None]/20,delta[...,5:]@R[:,None]/10,(other[...,5:]-other[:,:,-1:,5:])@R[:,None]/2,np.broadcast_to(ok[:,:,None,None],other.shape[:-1]+(1,))],-1).clip(-3,3)*ok[:,:,None,None]
    q=pos[:,None]+v[:,None,None]*np.linspace(0,3,6)[None,:,None]*R[:,None,:,0]
    d,ix=tree.query(q); u=lines[ix]; c,s=np.moveaxis(u[:,:,2:4]@R,-1,0);rel=(u[:,:,:2]-q)@R
    orient=np.stack([rel[:,:,0]/5,rel[:,:,1]/5,c*c-s*s,2*c*s,u[:,:,4]/6,d<5],-1)*(d<5)[...,None]
    z=np.column_stack([x,social.reshape(len(v),-1),orient.reshape(len(v),-1)]).astype('f')
    loc,_,l,h=[a.numpy().astype(float) for a in net(torch.from_numpy(z),torch.from_numpy(m),torch.from_numpy(v.astype('f')))]
    path=loc@R[:,None].swapaxes(-1,-2)+pos[:,None,None]
    ok=sh.covers(area,sh.linestrings(np.concatenate([np.broadcast_to(pos[:,None,None],path[:,:,:1].shape),path],axis=2)))
    mass=softmax(l,axis=1); keep=mass*ok
    mass=np.where(keep.sum(1,keepdims=True)>1e-10,keep/np.maximum(keep.sum(1,keepdims=True),1e-12),mass)
    dt=.2
    # Convert modal polylines to distance along known routes. Disallow reverse motion.
    diff=np.diff(loc,axis=2,prepend=np.zeros_like(loc[:,:,:1]))
    ds=np.linalg.norm(diff,axis=3)*np.where(diff[:,:,:,0]>=0,1,0)
    rate=(mass[:,:,None]*ds).sum(1)/dt
    rate=(1-expit(h[:,None]))*rate+expit(h[:,None])*v[:,None]
    rate=np.clip(rate,np.maximum(0,v[:,None]-6*np.arange(1,16)*dt),v[:,None]+2*np.arange(1,16)*dt)
    dist=np.cumsum(rate,axis=1)*dt
    t=np.arange(16)*dt
    return np.array([np.interp(T,t,np.r_[0,x])+np.maximum(T-3,0)*r[-1] for x,r in zip(dist,rate)])
T=np.arange(1,43)*.1
def continued(route,s):
    # Tangent extension after finite stored route; avoid an artificial stationary car.
    ans=axis(route,s)
    return ans
def respond(base,ego,ref,origin,speed,follow):
    # base is [speed hypothesis,time,1] progress; estimate braking after delayed perception.
    # When ego is ahead on a predicted collision course, compare braking space and conflict distance.
    other=axis(ref,origin+base)
    dx=ego[...,:2]-other[...,:2]
    c=np.cos(other[...,2]);s=np.sin(other[...,2])
    along=dx[...,0]*c+dx[...,1]*s
    rel=np.cos(ego[...,2]-other[...,2])
    g=separation(ego,other)
    danger=(g<.35)&(along>0)&(rel>-.65)
    first=np.argmax(danger,axis=1)
    # At most 1.5 s look-ahead on top of the reaction lag.
    lag=np.array([.4,.6,.8])[:,None]
    tt=T[first]
    onset=np.maximum(lag,tt-1.5+lag)
    # Select delayed braking only if the vehicle can still change its progress before arrival.
    b=np.minimum(4.5,2*np.maximum(.0,1.55-np.min(g,axis=1))/np.maximum((tt-onset)**2,.25))
    b*=danger.any(1)&(speed>.35)
    dv=np.maximum(0,T[None,:,None]-onset[:,None,:])
    shift=.5*b[:,None,:]*dv**2
    if follow:
        # Future same-direction car-following. The driver sees only the past at each step.
        # Avoid double counting deceleration already represented by the motion prediction.
        lateral=np.abs(dx[...,1]*c-dx[...,0]*s)
        extra=np.diff(base,axis=1,prepend=0.)/.1
        relative=np.diff(along,axis=1,prepend=along[:,0:1])/.1
        observed=((along>0)&(rel>.9)&(lateral<1.7))
        accel=np.maximum(0.,.4*(BASE+2.+1.2*extra-along)-relative)
        already=np.maximum(0.,-np.diff(extra,axis=1,prepend=extra[:,0:1])/.1)
        correction=np.where(observed,np.clip(accel-already,0,4.5),0.)
        # A delayed acceleration impulse contributes to progress only during the next second.
        tau=T[None,:,None]-T[None,None,:]-lag[:,:,None]
        kernel=np.clip(tau,0,1.)*.1
        shift=np.maximum(shift,kernel@correction)
    updated=base-shift
    return np.maximum.accumulate(np.maximum(0,updated),axis=1)
class Planner:
    def __init__(self,init,targets,cruise,mode):
        self.refs=[maps[k] for k in init]
        self.targets=targets;self.mode=mode;self.cruise=cruise
        self.start=self.init=self.target=self.brake=0.;self.duration=25.
        self.primary=None
    def reserve(self,pos,v):
        p=pos[0];margin=1.e6
        if self.target or v[0]<2.5:return 0.
        for j,route in enumerate(self.refs[1:],1):
            if self.refs[0] is route:continue
            walk=axis(route,pos[j]+v[j]*np.array([0,1.5]))
            si,off=coord(self.refs[0],*walk[0,:2])
            ahead,lat=coord(self.refs[0],*walk[-1,:2])
            if abs(lat)>1.1 or abs(lat)>abs(off)+.3 or ahead-p>55:continue
            if np.cos(walk[-1,2]-axis(self.refs[0],ahead)[2])<.94:continue
            if abs(off)<1.3 and np.cos(walk[0,2]-axis(self.refs[0],si)[2])>.95:continue
            gap=ahead-1.5*v[j]-p-BASE
            if gap<-.5:continue
            margin=min(margin,gap+(v[j]**2-v[0]**2)/8-.55*v[0])
        return float(np.clip(.55*(1.5-margin),1.5,5.5)) if margin<1.5 else 0.
    def decide(self,history):
        pos,v,xy,_=history[-1]
        a=(v-history[-11][1])/.5
        p=pos[0];d=coord(self.refs[0],*xy[0,:2])[1]
        choices=self.targets if not self.target else [self.target]
        dest,b,span=np.array([(y,z,scale) for y in choices for scale in ([1.83,2.55] if y and not self.target else [2.55]) for z in (0.,1.5,2.5,3.5,4.5,5.5)]).T
        # The last action already saturates the actuator.
        req=self.reserve(pos,v)
        t=T[None,:,None]; lag=.15
        be=np.minimum(4.25,.78*b)
        z=np.minimum(np.maximum(t-lag,0),v[0]/np.maximum(be,.001))
        path=p+v[0]*(np.minimum(t,lag)+z)-.5*be*z**2
        ego=axis(self.refs[0],path)
        end=np.full_like(b,self.duration) if self.target else np.maximum(14.,span*v[0])
        origin=self.start if self.target else p
        base=self.init if self.target else d
        # If necessary lengthen only the unfinished part of a committed change.
        duration_adjust=False
        if self.target and self.mode!='nocap':
            for it in range(10):
                if check_limits(p,v[0],origin,end,base,dest,b,self.refs[0],self.mode)[0].any():break
                if p>=origin+end[0]:break
                # Keep the current phase and increase the remaining path length.
                phase=np.clip((p-origin)/end[0],0.,1.)
                end=end*1.15
                origin=p-phase*end[0]
                duration_adjust=True
        f=np.clip((path-origin)/end,0.,1.)
        y=base+(dest-base)*taper(f)
        ego[...,0]-=y*np.sin(ego[...,2]);ego[...,1]+=y*np.cos(ego[...,2])
        ego[...,2]+=np.arctan(6*(dest-base)*f*(1-f)/end)
        valid,eta,ay=check_limits(p,v[0],origin,end,base,dest,b,self.refs[0],self.mode)
        orig_valid=valid.copy()
        if self.mode=='nocap':valid[:]=True
        reserve=(b>=req-1e-9)|(dest!=0.)
        reserve_hit=bool((valid&reserve).any())
        if reserve_hit:valid&=reserve
        if not valid.any():raise ValueError('no physically admissible proposal')
        net=progress(history)
        fixed=[];dependent=[];neural=[];route_all=[]
        for j,r in enumerate(self.refs[1:],1):
            u=v[j]
            s,off=coord(self.refs[0],*xy[j,:2])
            lead=(a[j]<-2.75 and s>p and abs(off)<1.6 and np.cos(xy[j,2]-axis(self.refs[0],p)[2])>.85)
            brake=np.clip(-a[j],0,4.5) if lead else 0.
            w=np.where(u>.25,np.maximum(0,u+np.array([-.4,0.,.4])[:,None,None]),0.)
            dt=np.minimum(t,w/max(.001,brake))
            sr=w*dt-.5*brake*dt**2
            sn=net[j-1][None,:,None]
            # Retain the measured braking-leader hypothesis when stronger than the network.
            sf=sr if self.mode=='route' else np.maximum(0.,sr+(.5*(sn-u*t) if not lead else np.minimum(0.,.5*(sn-sr[1:2]))))
            sf=np.maximum.accumulate(sf,axis=1)
            sj=respond(sf,ego,r,pos[j],u,self.mode!="trigger")
            fixed.append(axis(r,pos[j]+sf))
            dependent.append(axis(r,pos[j]+sj))
            neural.append(axis(r,pos[j]+sn))
            route_all.append(axis(r,pos[j]+sr))
        jf=np.stack(dependent,axis=3);fx=np.stack(fixed,axis=3)
        used=np.broadcast_to(fx,jf.shape) if self.mode=='fixed' else jf
        g=separation(ego[:,:,:,None],used)
        gf=separation(ego[:,:,:,None],fx)
        # Protect against an optimistic predicted yield when assessing the primary threat.
        def risk(g):return .5*(g<=0)+.5*np.clip(1-g/1.25,0,1)
        r=risk(g)
        neutral=risk(gf)
        first=np.where(neutral[1,:,0,:]>.05,T[:,None],np.inf).min(0)
        if self.primary is None and np.isfinite(first).any():self.primary=int(first.argmin())
        self_score=np.maximum(neutral,r).max(1).mean(0)
        score=self_score[:,self.primary] if self.primary is not None else np.zeros(len(b))
        peak=r.max(1)
        common=np.minimum(peak,peak[:,[0]]).max(2).mean(0)
        induced=np.maximum(peak-peak[:,[0]],0).max(2).mean(0)
        direct=peak.max(2).mean(0)
        cost=.005*b*b+.07*(dest!=0)
        if self.mode!='nocap':cost+=.008*eta**2
        if not self.target:cost+=2*((np.minimum(g,gf)[:,:5].min((0,1,3))<.10)&(dest!=0))
        allowed=valid&(score<=max(.05,score[valid].min()+1.e-8))
        if self.primary is None and np.any(valid&(dest==0)):allowed&=(dest==0)&(b<=np.min(b[valid&(dest==0)]))
        if not allowed.any():allowed=valid.copy()
        objective=direct if self.mode=='direct' else (common if self.mode=='nop' else common+induced)
        k=int(np.where(allowed,objective+cost,np.inf).argmin())
        ind=np.flatnonzero(valid&(dest==0))
        if ind.size and not self.target:
            emergency=ind[-1]
            if (dest[k]!=0 and direct[k]>.99 and direct[emergency]<=direct[k]+1e-10) or (dest[k]==0 and score[k]>.45):k=int(emergency)
        if self.target!=dest[k] or duration_adjust:self.start=origin;self.duration=end[k];self.init=base
        self.target=float(dest[k]);self.brake=float(b[k])
        info=dict(controller={key:float(getattr(self,key)) for key in ('start','duration','init','target','brake')},k=k,primary=self.primary,req=req,retimed=duration_adjust,span=float(end[k]),reserve_hit=reserve_hit,
              n=int(len(b)),excluded=int((~orig_valid).sum()),valid=bool(orig_valid[k]),rho=float(eta[k]),ay=float(ay[k]),brake=self.brake,target=self.target,
              score=score.tolist(),common=common.tolist(),induced=induced.tolist(),direct=direct.tolist(),cost=cost.tolist(),actions=np.stack([dest,b,end],1).tolist(),allowed=allowed.tolist(),mask=orig_valid.tolist(),all_eta=eta.tolist())
        for key,X,col,ii in [('fixed',fx,0,1),('joint',jf,k,1),('axis',np.stack(neural,3),0,0),('route',np.stack(route_all,3),0,1)]:
            info['xy_'+key]=X[ii,[4,9,19],col,:,:2].tolist()
        return info
if __name__=='__main__':
    maps=dict(np.load('Town05.npz'))
    net,area,lines,tree=startup()
    for line in sys.stdin:
        q=json.loads(line)
        if 'init' in q:pl=Planner(**q);out={}
        else:
            t=time.perf_counter()
            out=pl.decide([tuple(map(np.asarray,row)) for row in q['obs']])
            out['compute_ms']=1000*(time.perf_counter()-t)
        print(json.dumps(out,allow_nan=False),flush=True)
