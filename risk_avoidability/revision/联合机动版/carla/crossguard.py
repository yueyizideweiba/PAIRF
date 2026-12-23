"""Lane-relative candidate steering and braking on shared route continuations."""
import numpy as np
from traffic import BASE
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

def taper(s):
    x=np.clip(s,0.,1.)
    return x*x*(3-2*x)

class Selector:
    def __init__(self,refs,mode,targets,cruise):
        self.refs,self.mode,self.targets,self.cruise=refs,mode,targets,cruise
        self.primary=None;self.target=0.;self.brake=0.;self.start=0.;self.duration=25.
        self.init=0.;self.dwell=0.

    def decide(self,obs):
        pos,v,xy,_=obs
        p=pos[0]
        if self.mode=='normal':return {}
        x0,y0,q=axis(self.refs[0],p)
        d=(xy[0,1]-y0)*np.cos(q)-(xy[0,0]-x0)*np.sin(q)
        choices=self.targets if not self.target else [self.target]
        if self.mode=='brake':choices=[0.]
        candidates=[(y,b) for y in choices for b in (0.,1.5,2.5,3.5,4.5,5.5,6.5)]
        dest,b=np.array(candidates).T
        n0=len(dest)
        # An additional phased lane shift begins after slowing down. Avoid
        # entering the side lane before a parallel vehicle has passed.
        if self.mode in ('full','gated','reduced') and len(choices)>1:
            for wait in [1.,1.25,1.5]:
                for dst in choices[1:]:
                    candidates.append((dst,5.5))
        dest,b=np.array(candidates).T
        pause=np.r_[np.zeros(n0),np.repeat([1.,1.25,1.5],len(choices)-1)][:len(b)]
        ts=np.arange(1,43)*.1
        t=ts[None,:,None]
        lag=.15
        h=np.maximum(0,t-lag)
        # Nominal braking dynamics with a delayed initial response.
        b_eff=np.minimum(4.25,.78*b)
        rate=np.maximum(b_eff,.001)
        z=np.minimum(h,v[0]/rate)
        path=p+v[0]*(np.minimum(t,lag)+z)-.5*b_eff*z**2
        ego=axis(self.refs[0],path)
        end=self.duration if self.target else max(14.,1.83*v[0])
        origin=self.start if self.target else p
        base=self.init if self.target else d
        if not self.target:
            origin=p+v[0]*pause-.5*b_eff*pause**2
            end=np.where(pause>0,np.maximum(10.,(v[0]-b_eff*pause)*1.42),end)
        f=(path-origin)/end
        y=base+(dest-base)*taper(f)
        ego[...,0]-=y*np.sin(ego[...,2])
        ego[...,1]+=y*np.cos(ego[...,2])
        ego[...,2]+=np.arctan(6*(dest-base)*np.clip(f,0.,1.)*(1-np.clip(f,0.,1.))/end)
        # Independent route continuations, no access to controller coefficients.
        u=np.array([-.4,0.,.4])[:,None,None]
        gap=[]
        for j,route in enumerate(self.refs[1:],1):
            sj=pos[j]+np.where(v[j]>.25,np.maximum(0.,v[j]+u),0.)*t
            # Current followers may brake independently. Use the observed lane
            # and three response delays. No simulator driver parameters enter.
            sj0,offset=coord(self.refs[0],*xy[j,:2])
            if sj0<p-4.8 and abs(offset)<1.65 and np.cos(xy[j,2]-q)>.9:
                speeds=np.ones((len(u),len(b)))*v[j]
                x=np.full_like(speeds,sj0)
                tracks=[]
                for i,tm in enumerate(ts):
                    ii=np.maximum(0,i-np.array([4,6,8]))
                    ex=path[0,ii];ev=np.maximum(0,v[0]-b_eff*np.maximum(0,ts[ii,None]-lag))
                    xi=np.where((i<np.array([4,6,8]))[:,None],sj0,np.array(tracks+[x])[ii,np.arange(3)])
                    delta=ex-xi-BASE
                    closing=speeds-ev
                    respond=np.clip(.38*(delta-2.-1.2*speeds)-1.05*closing,-4.8,1.3)
                    a=np.where(np.abs(y[0,ii])<1.8,np.minimum(0.,respond),0.)
                    next_v=np.maximum(0,speeds+a*.1)
                    x=x+.05*(speeds+next_v)
                    speeds=next_v
                    tracks.append(x)
                sj=np.stack(tracks,1)-sj0+pos[j]
            gap.append(separation(ego,axis(route,sj)))
        g=np.stack(gap,-1)
        risk=.5*(g<=0)+.5*np.clip(1-g/1.25,0,1)
        if self.primary is None:
            first=np.where(risk[1,:,0,:]>.05,ts[:,None],np.inf).min(0)
            if not np.isfinite(first).any():return {}
            self.primary=int(first.argmin())
        z=risk[:,:,:,self.primary]
        score=z.max(1).mean(0)
        # Compare each candidate to continuing the current lane / committed
        # manoeuvre under the same speed and response assumptions.
        peak=risk.max(1)
        shared=np.minimum(peak,peak[:,[0]]).max(2).mean(0)
        extra=np.maximum(peak-peak[:,[0]],0).max(2).mean(0)
        direct=peak.max(2).mean(0)
        # Same manoeuvre cost and same tiered selection rule across policies.
        cost=.006*b*b+.024*(dest!=0)
        safe=score<=max(.05,score.min()+1e-8)
        nominal=int(np.argmin(np.where(safe,score+cost,np.inf)))
        projected=(g<=0.).any((1,3)).mean(0)
        # Before committing to a lane change, identify traffic that could
        # brake for a third vehicle. Compare a bounded braking continuation
        # against the nominal path. Never consume a future observation.
        impending=np.zeros(len(candidates),bool)
        if (not self.target and self.mode in ('full','gated','reduced')):
            plans=[axis(route,pos[j]+v[j]*ts) for j,route in enumerate(self.refs[1:],1)]
            for i,nominal_route in enumerate(plans):
                # Braking by a leading vehicle on a potential destination
                # lane matters only when it has a conflict ahead of its own.
                j=i+1
                d0,side=coord(self.refs[0],*xy[j,:2])
                if d0<p-BASE or v[j]<.25 or abs(side)<1.65 or np.cos(xy[j,2]-q)<.9:
                    continue
                if not any(separation(nominal_route,peer).min()<=0
                           for k,peer in enumerate(plans) if k!=i):
                    continue
                stop=np.minimum(t,v[j]/4.25)
                slowing=axis(self.refs[j],pos[j]+v[j]*stop-2.125*stop**2)
                impending |= (separation(ego,slowing)<=0.).any((0,1))
        if self.mode=='one':
            winner=nominal
        else:
            score2=dict(direct=direct,gated=direct,brake=direct,noP=shared,reduced=shared,full=shared+extra)[self.mode]
            if self.mode in ('full','gated','reduced'):
                # Keep the standard repertoire when primary-safe conventional
                # options include at least one non-contact choice.
                viable=(g>0.).all((0,1,3))
                if np.min(direct[:n0][safe[:n0]],initial=2.)<1.:
                    safe[n0:]=False
                else:
                    if viable.any() and not (viable&safe).any():
                        safe=viable
                    elif not viable.any():
                        wait_to_hit=np.where(g<=0.,ts[None,:,None,None],5.).min((0,1,3))
                        safe&=(wait_to_hit>=min(1.5,wait_to_hit[safe].max()))
                        if direct[safe].min()>=1.:
                            score2=np.maximum(0.,-g).max((1,3)).mean(0)
                            cost=.01*cost
                # Hard geometric contact takes priority over small changes in
                # clearance. Use the same rule in all three ranking arms.
                alternative=(projected==0.)&(~impending)
                if (safe&impending).any() and alternative.any():
                    # Only avoid lane entry when at least one alternative has
                    # zero overlap under all nominal and braking continuations.
                    safe=(safe&alternative) if (safe&alternative).any() else alternative
                least=np.min(projected[safe])
                safe&=(projected<=least+1e-9)
            # Pareto admissibility at equal or lower actuation cost. A
            # smaller shared peak may never make a jointly worse proposal
            # win against one with lower induced and absolute risk.
            if self.mode=='full':
                def weak(x):return x[:,None]<=x[None,:]+1e-10
                def better(x):return x[:,None]<x[None,:]-1e-10
                dominates=(safe[:,None]&weak(cost)&weak(direct)&weak(extra)
                    &(better(direct)|better(extra)))
                safe&=~dominates.any(0)
            # For the longitudinal-only comparison, use full braking to
            # mitigate impact if even max braking cannot clear the conflict.
            if self.mode=='brake' and np.min(score)>=1.-1e-10:
                winner=int(np.argmax(b_eff))
            else:
                winner=int(np.argmin(np.where(safe,score2+cost,np.inf)))
        if self.dwell and p<self.start:
            prefix=np.flatnonzero(b==5.5)
            winner=int(prefix[0])
        if self.target!=dest[winner]:
            self.dwell=pause[winner]
            self.start=float(origin[winner]);self.duration=float(end[winner]);self.init=d
        self.target=float(dest[winner]);self.brake=float(b[winner])
        return dict(guard=impending.tolist(),primary=self.primary+1,nominal=nominal,k=winner,actions=candidates,shared=shared.tolist(),extra=extra.tolist(),
                    projected=projected.tolist(),restricted=safe.tolist(),score=score.tolist(),multi=risk.max((1,3)).mean(0).tolist(),
                    target=self.target,brake=self.brake,wait=pause.tolist())

    def command(self,obs):
        pos,v,xy,_=obs
        acc=min(1.6,(self.cruise-v[0])*1.3)
        y=self.init+(self.target-self.init)*taper((pos[0]+max(3.7,v[0]*.41)-self.start)/self.duration)
        return (float(-self.brake if self.brake else acc),float(y),'brake' if self.brake else 'cruise')
