"""Shared feedback selector. Only E gets its selected acceleration."""
import numpy as np
from traffic import BASE,sees
from layout import axis,coord

def separation(a,b,W=1.082,L=BASE/2):
    dx=a[...,0]-b[...,0]
    dy=a[...,1]-b[...,1]
    ex,ey=np.cos(a[...,2]),np.sin(a[...,2])
    fx,fy=np.cos(b[...,2]),np.sin(b[...,2])
    u=np.abs(ex*fx+ey*fy);v=np.abs(ex*fy-ey*fx)
    g=np.maximum(abs(ex*dx+ey*dy),abs(fx*dx+fy*dy))-L*(1+u)-W*v
    w=np.maximum(abs(ex*dy-ey*dx),abs(fx*dy-fy*dx))-W*(1+u)-L*v
    return np.maximum(g,w)
def brake_plan(obs,refs,mode,van):
    p,v,xy,ped=obs
    H,L,S=map(int,mode[:3])
    score=mode[3:]
    # Constant brake after a possible short coast. Re-evaluate at 0.30 s.
    b=np.array([0.,1.,1.5,2.,2.5,3.,3.5,4.])
    lag=np.zeros(8)
    if L:
        b=np.r_[b,b[1:],b[1:]]
        lag=np.r_[lag,np.full(7,.3),np.full(7,.6)]
    ts=np.arange(1,1+(38 if H else 24))*.15
    T=ts[:,None,None]
    n=len(b)
    N=len(ts)
    dist=v[0]*T-.5*b*np.minimum(np.maximum(0,T-lag),v[0]/np.maximum(b,.01))**2
    # Exact stop integral for delayed constant brake.
    stop=lag+v[0]/np.maximum(b,.0001)
    dist-=v[0]*np.maximum(T-stop,0.)*(b>0.)
    xs=np.zeros((N+1,3,n,3));us=xs.copy()
    xs[0]=p[:3];us[0]=v[:3]
    xs[1:,:,:,0]=p[0]+dist
    us[1:,:,:,0]=np.maximum(v[0]-b*np.maximum(T-lag,0.),0.)
    # Reaction lags and desired headways are fixed without access to agent settings.
    # Stop assuming a fixed predecessor after paths diverge.
    split=[]
    for i in range(2):
        test=np.arange(-6.,70.,.25)
        apart=np.flatnonzero(np.linalg.norm(axis(refs[i],test)[:,:2]-axis(refs[i+1],test)[:,:2],axis=1)>1.6)
        split.append(test[apart[0]] if len(apart) else np.inf)
    for idx in range(N):
        z=np.maximum(0,idx-np.array([2,3,5]))
        u=us[z,np.arange(3)]
        x=xs[z,np.arange(3)]
        rel=x[:,:,:2]-x[:,:,1:]-BASE
        want=1.9+u[:,:,1:]*np.array([1.1,1.3,1.6])[:,None,None]
        a=np.clip(.40*(rel-want)-1.0*(u[:,:,1:]-u[:,:,:2]),-5.,1.35)
        a=np.where(x[:,:,:2]>split,np.clip((7.-u[:,:,1:])*.72,-3.,1.3),a)
        before=us[idx,:,:,1:]
        after=us[idx+1,:,:,1:]=np.maximum(0.,before+.15*a)
        xs[idx+1,:,:,1:]=xs[idx,:,:,1:]+.075*(before+after)
    paths=[axis(refs[j],xs[1:,:,:,j]) for j in range(3)]
    for j in range(3,len(p)):paths.append(axis(refs[j],p[j]+T*v[j]))
    pairs=[(i,j) for i in range(3) for j in range(i+1,len(p))]
    raw=[separation(paths[i],paths[j]) for i,j in pairs]
    visible=ped is not None and sees(xy[0],ped,xy[van] if van is not None else None)
    if visible:
        x,y,vx,vy=ped
        for i in range(3):
            xx,yy,yaw=np.moveaxis(paths[i],-1,0)
            dx=x+vx*T-xx;dy=y+vy*T-yy
            gap=np.maximum(abs(dx*np.cos(yaw)+dy*np.sin(yaw))-2.9,abs(dy*np.cos(yaw)-dx*np.sin(yaw))-1.65)
            raw.append(gap);pairs.append((i,'p'))
    gap=np.stack(raw,-1)
    e0=np.array([i==0 for i,j in pairs])
    a=.5*(gap<=0.)+.5*np.clip(1.-gap/1.25,0,1)
    g=a[:,:,:,e0].max((0,3))
    risk=g.mean(0)
    fee=.008*(dist[18,0,0]-dist[18,0])+.0001*b*b
    valid=b<=2. if ((b<=2.)&(risk<=.05)).any() else np.ones(n,bool)
    nominal=0 if risk[0]<=.05 else int(np.where(valid&(risk<=max(.05,risk.min()+.02)),fee+risk,np.inf).argmin())
    valid&=(risk<=risk[nominal]+1e-10)&~((g>=1.)&(g[:,[nominal]]<1.)).any(0)
    if risk[nominal]>.05:valid&=np.arange(n)==nominal
    z=a[:,:,:,~e0]
    active=np.ptp(z[:,:,valid],axis=2,keepdims=True)>1e-9
    z=z*active if S else z
    common=np.minimum(z,z[:,:,[0]]).max((0,3)).mean(0)
    extra=np.maximum(z-z[:,:,[0]],0).max((0,3)).mean(0)
    direct=z.max((0,3)).mean(0)
    J=fee+risk+dict(ego=0.,noP=common,direct=direct,full=common+extra)[score]
    k=int(np.where(valid,J,np.inf).argmin()) if score!='ego' and active.any() else nominal
    return float(b[k] if lag[k]==0 else 0.),dict(k=k,r=nominal,visible=visible,lag=float(lag[k]),risk=risk.tolist(),eligible=valid.tolist(),common=common.tolist(),extra=extra.tolist(),direct=direct.tolist(),active=int(active.sum()))
def feedback(obs,refs,brake,van,desired,visible):
    """Identical speed cap, stopped-vehicle restart and pedestrian gap guard."""
    p,v,xy,ped=obs
    path=refs[0]
    q=axis(path,p[0]+np.arange(1,15))
    turn=np.max(np.abs(np.diff(q[:,2])))
    cap=min(desired,np.sqrt(3.2/max(turn,.01)))
    req=min(1.7,1.5*(cap-v[0]))
    cause='free' if req>=0 else 'bend'
    if brake>0. and req>-brake:req,cause=-brake,'plan'
    t=np.arange(.2,4.61,.2)
    tt=np.minimum(t,np.maximum(0.,(cap-v[0])/1.6))
    s=p[0]+v[0]*tt+.8*tt**2+max(v[0],cap)*(t-tt)
    ego=axis(path,s)
    if req>0.:
        for j in range(3,len(p)):
            peer=axis(refs[j],p[j]+v[j]*t)
            if np.min(separation(ego,peer))<.85:
                req,cause=0.,'hold'
                break
    if visible:
        x,y,vx,vy=ped
        dx=x+vx*t-ego[:,0];dy=y+vy*t-ego[:,1]
        ss,off=coord(path,x,y)
        lateral=vy*np.cos(axis(path,ss)[2])-vx*np.sin(axis(path,ss)[2])
        if (abs(off)<1.75 or (abs(off)<5.7 and off*lateral<-.3)) and 0<ss-p[0]<24.:
            stop=max(.2,ss-p[0]-4.8-.35*v[0])
            safe=-min(5.,v[0]**2/(2*stop)) if v[0]>.2 else -1.
            if safe<req:req,cause=safe,'yield'
        near=np.hypot(dx,dy)<4.
        if near.any():
            safe=-min(5.,v[0]**2/(2*max(.2,s[near][0]-p[0]-.8)))
            if safe<req:req,cause=safe,'ped'
    return float(max(-5.,req)),cause
