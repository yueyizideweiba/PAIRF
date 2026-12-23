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
        self.init=0.;self.age=0

    def decide(self,history):
        obs=history[-1]
        # Causal, 0.5 s lookback. No hazard onset or future command is provided.
        observed_a=(obs[1]-history[-11][1])/.5
        pos,v,xy,_=obs
        p=pos[0]
        if self.mode=='normal':return {}
        x0,y0,q=axis(self.refs[0],p)
        d=(xy[0,1]-y0)*np.cos(q)-(xy[0,0]-x0)*np.sin(q)
        choices=self.targets if not self.target else [self.target]
        if self.mode=='brake':choices=[0.]
        candidates=[(y,b) for y in choices for b in (0.,1.5,2.5,3.5,4.5,5.5,6.5)]
        dest,b=np.array(candidates).T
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
        f=(path-origin)/end
        y=base+(dest-base)*taper(f)
        ego[...,0]-=y*np.sin(ego[...,2])
        ego[...,1]+=y*np.cos(ego[...,2])
        ego[...,2]+=np.arctan(6*(dest-base)*np.clip(f,0.,1.)*(1-np.clip(f,0.,1.))/end)
        # Independent route continuations, no access to controller coefficients.
        u=np.array([-.4,0.,.4])[:,None,None]
        gap=[]
        for j,route in enumerate(self.refs[1:],1):
            speed=np.where(v[j]>.25,np.maximum(0.,v[j]+u),0.)
            # Braking leaders continue decelerating for a bounded time.
            along=coord(self.refs[0],*xy[j,:2])
            braking=(observed_a[j]<-2.75 and along[0]>p and abs(along[1])<1.6 and np.cos(xy[j,2]-q)>.85)
            decel=np.clip(-observed_a[j],0,4.5) if braking else 0.
            dt=np.minimum(t,speed/max(.001,decel))
            sj=pos[j]+speed*dt-.5*decel*dt**2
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
        # Ordinary short-horizon baseline also considers all actors,
        # assigning the same 4.2 s focus to the primary hazard as the others.
        short=np.maximum(z.max(1),risk[:,:10].max((1,3))).mean(0)
        score=z.max(1).mean(0)
        # Compare each candidate to continuing the current lane / committed
        # manoeuvre under the same speed and response assumptions.
        peak=risk.max(1)
        shared=np.minimum(peak,peak[:,[0]]).max(2).mean(0)
        extra=np.maximum(peak-peak[:,[0]],0).max(2).mean(0)
        direct=peak.max(2).mean(0)
        # Same manoeuvre cost and same tiered selection rule across policies.
        cost=.005*b*b+.070*(dest!=0)
        # If a longitudinal leader will collide even under maximum braking,
        # choose maximum braking rather than treating all collisions as equal.
        # An adjacent car may block either lane in every policy.
        if not self.target:
            blocked=(g[:,:5].min((0,1,3))<.1)&(dest!=0)
            cost+=2*blocked
        safe=score<=max(.05,score.min()+1e-8)
        # A turn is optional. If all retained choices are expected to
        # produce contact in each branch, reopen the braking option.
        # Apply the same test with each policy's own observation horizon.
        search=short if self.mode=='one' else direct
        if not self.target and np.min(search[safe])>.99:
            safe[6]=True
        nominal=int(np.argmin(np.where(safe,score+cost,np.inf)))
        score2=dict(one=short,direct=direct,brake=direct,noP=shared,full=shared+extra)[self.mode]
        winner=int(np.argmin(np.where(safe,score2+cost,np.inf)))
        if (not self.target and dest[winner]!=0 and search[winner]>.99
            and search[6]<=search[winner]+1e-10):
            winner=6
        if dest[winner]==0 and score[winner]>.45 and not self.target:
            winner=6
        if self.target!=dest[winner]:
            self.start=p;self.duration=end;self.init=d
        self.target=float(dest[winner]);self.brake=float(b[winner])
        return dict(primary=self.primary+1,nominal=nominal,k=winner,actions=candidates,shared=shared.tolist(),extra=extra.tolist(),
                    score=score.tolist(),observed_a=observed_a.tolist(),multi=risk.max((1,3)).mean(0).tolist(),short=short.tolist(),cost=cost.tolist(),per_object=peak.mean(0).tolist(),
                    target=self.target,brake=self.brake)

    def command(self,obs):
        pos,v,xy,_=obs
        acc=min(1.6,(self.cruise-v[0])*1.3)
        y=self.init+(self.target-self.init)*taper((pos[0]+max(3.7,v[0]*.41)-self.start)/self.duration)
        return (float(-self.brake if self.brake else acc),float(y),'brake' if self.brake else 'cruise')
