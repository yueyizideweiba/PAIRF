"""Ego-only planning using a single risk reduction per response hypothesis.
The original controller and the simulator share the same observation channel.
"""
import json,sys
import numpy as np
import following as f
from stopping import Planner as Legacy

from following import coord, axis, check_limits, taper, T, progress, respond, separation, BASE
MODES={'strict','lean','no_gap','no_floor','no_primary','no_response','no_net','no_emergency','split','no_steer','only_primary'}
class Planner(f.Planner):
    """Evaluate only executable actions from the current observation.
    Paired increments are retained for attribution and the split-score experiment.
    """
    def __init__(self,init,targets,cruise,mode):
        if mode not in MODES or not targets or targets[0]!=0:
            raise ValueError((mode,targets))
        super().__init__(init,targets,cruise,mode)


    def decide(self,history):
        pos,v,xy,_=history[-1]
        a=(v-history[-11][1])/.5
        p=pos[0];d=coord(self.refs[0],*xy[0,:2])[1]
        choices=self.targets if not self.target else [self.target]
        if self.mode=='no_steer': choices=[0.]
        dest,b=np.array([(y,z) for y in choices for z in (0.,1.5,2.5,3.5,4.5,5.5)]).T
        # The last action already saturates the actuator.
        t=T[None,:,None]; lag=.15
        be=np.minimum(4.25,.78*b)
        z=np.minimum(np.maximum(t-lag,0),v[0]/np.maximum(be,.001))
        path=p+v[0]*(np.minimum(t,lag)+z)-.5*be*z**2
        ego=axis(self.refs[0],path)
        end=np.full_like(b,self.duration if self.target else max(14.,2.55*v[0]))
        origin=self.start if self.target else p
        base=self.init if self.target else d
        # If necessary lengthen only the unfinished part of a committed change.
        duration_adjust=False
        if self.target:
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
        if not valid.any(): raise ValueError('no feasible action')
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
            sf=sr if self.mode=='no_net' else np.maximum(0.,sr+(.5*(sn-u*t) if not lead else np.minimum(0.,.5*(sn-sr[1:2]))))
            sf=np.maximum.accumulate(sf,axis=1)
            sj=respond(sf,ego,r,pos[j],u,True)
            fixed.append(axis(r,pos[j]+sf))
            dependent.append(axis(r,pos[j]+sj))
            neural.append(axis(r,pos[j]+sn))
            route_all.append(axis(r,pos[j]+sr))
        jf=np.stack(dependent,axis=3);fx=np.stack(fixed,axis=3)
        used=np.broadcast_to(fx,jf.shape) if self.mode=='no_response' else jf
        g=separation(ego[:,:,:,None],used)

        gf=separation(ego[:,:,:,None],fx)
        def risk(g):
            return .5*(g<=0)+.5*np.clip(1-g/1.25,0,1)
        neutral=risk(gf)
        r=risk(g)
        first=np.where(neutral[1,:,0,:]>.05,T[:,None],np.inf).min(0)
        if self.primary is None and np.isfinite(first).any():self.primary=int(first.argmin())
        leader=np.maximum(neutral,r).max(1).mean(0)
        ref=leader[:,self.primary] if self.primary is not None else np.zeros(len(b))
        peak=r.max(1)
        score=peak.max(2).mean(0)
        cost=.005*b*b+.07*(dest!=0)
        req=0. if self.mode=='no_floor' else self.reserve(pos,v)
        feasible=valid&((b>=req-1e-9)|(dest!=0.))
        if not feasible.any():feasible=valid.copy()
        allowed=feasible.copy()
        if not self.target:
            # Do not change lanes into a side-by-side vehicle or into too little
            # headway behind a potential new leader. Test both sides together.
            clear=feasible.copy()
            # A moving-gap test does not replace the lane-change veto near
            # cross traffic. It is an escape option behind a braking leader.
            follow_emergency=False
            if self.primary is not None:
                h=1+self.primary
                hd,dy=coord(self.refs[0],*xy[h,:2])
                aligned=np.cos(xy[h,2]-axis(self.refs[0],hd)[2])>.90
                stay=feasible&(dest==0.)
                follow_emergency=(hd>p and abs(dy)<1.6 and aligned and a[h]<-2.75
                                  and stay.any() and ref[stay].min()>.05)
            for j,row in enumerate(xy[1:],1):
                sp,off=coord(self.refs[0],*row[:2])
                if np.cos(row[2]-axis(self.refs[0],sp)[2]) < .9: continue
                overlap=(np.abs(off-dest)<1.7)&(dest!=0.)
                if -BASE < sp-p < BASE + 2. + (.15+.25)*v[0]:
                    # Only re-admit an offset behind a moving, aligned leader
                    # that stays ahead even if the driver does not respond.
                    relax = np.zeros_like(overlap)
                    if follow_emergency and sp-p>BASE+2 and v[j]>0 and np.cos(row[2]-axis(self.refs[0],sp)[2])>.98:
                        gap0=sp-p-BASE
                        horizon=np.minimum(t,2.55)
                        # Constant observed speed minus 0.4 m/s, including observed deceleration.
                        vf=max(0.,v[j]-.4)
                        decel=max(0.,-a[j])
                        dur=np.minimum(horizon,vf/max(decel,.001))
                        leader_m=vf*dur-.5*decel*dur**2
                        tau=np.minimum(np.maximum(horizon-lag,0.),v[0]/np.maximum(.001,be))
                        ego_m=v[0]*(np.minimum(horizon,lag)+tau)-.5*be*tau**2
                        dv=np.maximum(0.,v[0]-be*tau-(vf-decel*dur))
                        reserve=gap0+leader_m-ego_m-2.-(.15+.25)*dv
                        relax=(reserve.min((0,1))>=0.)&(b>0)&(neutral[:,:,:,j-1].max((0,1))<=.05)
                    clear &= ~overlap|relax
            if self.mode!='no_gap' and clear.any(): allowed=clear
            if self.mode=='no_primary':pass
            elif self.primary is None:
                allowed &= (dest==0)&(b==b[feasible&(dest==0)].min())
            else:
                safe=allowed & (ref<=.05)
                if safe.any():
                    # A primary-only cutoff must not force a high-risk lane change.
                    # The right-hand limit at positive clearance is 0.5.
                    if self.mode!='strict' and (dest[safe]!=0).all() and score[safe].min()>=.5:
                        safe |= allowed & (dest==0) & (np.maximum(score,ref)<.5)
                    allowed=safe
        if not allowed.any():raise ValueError('empty admissible set')
        # Components are diagnostics unless the split ablation is selected.
        common=np.minimum(peak,peak[:,[0]]).max(2).mean(0)
        induced=np.maximum(peak-peak[:,[0]],0).max(2).mean(0)
        objective=common+induced if self.mode=='split' else score
        if self.mode=='only_primary': objective=ref
        initial=k=int(np.argmin(np.where(allowed,objective+cost,np.inf)))
        by_pair=peak.mean(0)
        # A saturated forward hazard must not release the brakes merely
        # because coasting is cheaper. Do not do this for a rear threat.
        forward=coord(self.refs[0],*xy[1+by_pair[k].argmax(),:2])[0]>p
        if self.mode!='no_emergency' and dest[k]==0 and forward and score[allowed].min()>=.5:
            same=allowed&(dest==0)
            k=int(np.flatnonzero(same & (score<=score[same].min()+1.e-9))[-1])
        if self.target!=dest[k] or duration_adjust:self.start=origin;self.duration=end[k];self.init=base
        self.target=float(dest[k]);self.brake=float(b[k])
        return dict(controller={key:float(getattr(self,key)) for key in ('start','duration','init','target','brake')},k=k,
             n=len(b),valid=bool(valid[k]),mask=valid.tolist(),target=self.target,span=float(end[k]),brake=self.brake,
             ay=float(ay[k]),rho=float(eta[k]),actions=np.stack([dest,b,end],axis=1).tolist(),allowed=allowed.tolist(),
             score=score.tolist(),initial=initial,primary=self.primary,ref=ref.tolist(),req=float(req),
             common=common.tolist(),induced=induced.tolist(),objective=objective.tolist(),forward=bool(forward),
             cost=cost.tolist(),by_pair=by_pair.tolist(),retimed=duration_adjust,
             xy_fixed=fx[1,[4,9,19],0,:,:2].tolist(),xy_joint=used[1,[4,9,19],k,:,:2].tolist(),
             xy_route=np.stack(route_all,3)[1,[4,9,19],0,:,:2].tolist(),
             xy_axis=np.stack(neural,3)[0,[4,9,19],0,:,:2].tolist())

if __name__=='__main__':
    f.maps=dict(np.load('Town05.npz'))
    f.net,f.area,f.lines,f.tree=f.startup()
    for line in sys.stdin:
        q=json.loads(line)
        if 'init' in q:
            base=Legacy if q['mode'] in ('joint','direct','nocap','nop','late') else Planner
            pl=base(**q);out={}
        else:out=pl.decide([tuple(map(np.asarray,row)) for row in q['obs']])
        print(json.dumps(out,allow_nan=False),flush=True)
