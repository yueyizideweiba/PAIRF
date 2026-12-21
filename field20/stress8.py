"""A paired audit against an independent crossing car. No access to scenario type or actual delay."""
from solver6 import *
import solver6
def control(obs,poses,valid,pol):
    if pol in ('node','guard'):
        return solver6.control(obs,poses,valid,pol)
    base,log=solver6.control(obs,poses,valid,'guard')
    parent=log[:,1].astype(int)
    # Test ONLY the change made for the benefit of neighboring vehicles.
    ix=np.flatnonzero((parent!=base)&(abs(np.cos(obs[:,-1,3,4]))>.70710678))
    if len(ix)==0:return base,log
    x=obs[ix,-1];choice=np.column_stack((parent[ix],base[ix]))
    xx,yy,h=[z[ix[:,None],choice] for z in poses]
    # Margin to an independently moving crossing agent, at the same speed
    # or accelerating after temporary braking. Keep a paired comparison.
    t=np.arange(1,76)*.04
    v=x[:,3,3];prev=obs[ix,-20,3,3]
    targets=np.stack([v,np.maximum(prev,v)+1.5,np.maximum(prev,v)+3.],axis=1)
    ramp=np.minimum((targets-v[:,None])[:,:,None]/2.5,t)
    y=x[:,3,1,None,None]+v[:,None,None]*ramp+1.25*ramp*ramp+targets[:,:,None]*(t-ramp)
    dx=(xx+(x[:,0,0]-x[:,3,0])[:,None,None])[:,:,None]
    dy=(yy+x[:,0,1,None,None])[:,:,None]-y[:,None]
    c=np.cos(h)[:,:,None];s=np.sin(h)[:,:,None]
    u=.5*(L*(1+abs(s))+W*abs(c));w=.5*(W*(1+abs(s))+L*abs(c))
    gap=np.maximum(np.maximum(abs(dx*c+dy*s)-u,abs(dy*c-dx*s)-w),np.maximum(abs(dx)-w,abs(dy)-u)).min(-1)
    r=.5*(gap<=0)+.5*np.clip(1-gap/1.5,0,1)
    veto=(r[:,1]-r[:,0]>.02).any(1)
    if pol=='netdiff':veto=r[:,1].mean(1)-r[:,0].mean(1)>.02
    if pol=='later':veto=(x[:,3,1]<-3.225)&(x[:,3,0]>x[:,0,0])
    base[ix[veto]]=parent[ix[veto]]
    return base,log
