"""Independent kinematic check, using only observations available at the switch."""
import numpy as np
from evaluate import gaps
from method import ACTIONS,DELAYS,TIMES,histories,vehicle_paths,choose,MOTOR
def reserve(history,eid):
    tab,h,valid=histories(history,eid)
    e=tab.iloc[0]
    speed=np.linalg.norm(h[0,-1,5:])
    s=np.array([e.x,e.y,e.yaw,e.L,e.W,speed])
    paths=vehicle_paths(s).reshape((40,len(TIMES),3))
    x,y,t=paths.transpose(2,0,1)[:,None]
    obs=tab.iloc[1:]
    pp=h[1:,-1,:2]
    # Differentiate over a short interval to damp 10 Hz position jitter.
    avg=(pp-h[1:,-11,:2])/.4
    avg[~valid[1:,-11]]=h[1:,-1,5:][~valid[1:,-11]]
    u=np.stack([np.cos(obs.yaw),np.sin(obs.yaw)],axis=-1)
    rates=-(h[1:,-1,2]-h[1:,-11,2])/.4
    motor=obs.cls.isin(MOTOR).values
    rates[~valid[1:,-11]|~motor]=0.
    rates=np.clip(rates,-.6,.6)
    v=np.maximum(0.,(u*avg).sum(1))
    vec=np.array([np.cos(e.yaw),np.sin(e.yaw)])
    rel=pp-s[:2]
    rear=((u@vec)>.8)&((rel@vec)<0.)&(np.abs(rel@np.array([-vec[1],vec[0]]))<(e.W+obs.W.values)*.5+.5)
    length,width=obs.L.values[:,None,None],obs.W.values[:,None,None]
    metrics=[]
    for ang,sc in [(0.,1.),(1.,1.),(0.,1.1),(0.,.9)]:
        tt=TIMES[None,:]
        alpha=obs.yaw.values[:,None]+rates[:,None]*ang*tt
        theta=obs.yaw.values[:,None]+rates[:,None]*ang*(tt-.02)
        pred=pp[:,None]+np.cumsum((v[:,None,None]*sc*np.stack([np.cos(theta),np.sin(theta)],axis=-1))*.04,1)
        pred[~motor]=pp[~motor,None]+tt[:,:,None]*avg[~motor,None]
        g=gaps(x,y,t,e.L,e.W,pred[:,None,:,0],pred[:,None,:,1],alpha[:,None],length,width)
        metrics.append(g.min(2).reshape(len(tab)-1,2,20))
    return np.array(metrics),rear
def reselect(hist,eid,valid,F,H):
    g,rear=reserve(hist,eid)
    # Smooth bounded gap severity.  One shared speed branch across all targets.
    s=.5*(g<=0.)+.5*np.clip(1.-g/1.5,0,1)
    out={}
    for label,idx in [('cv',[0]),('turn',[0,1]),('spread',[0,1,2,3])]:
        r=s[idx].max(1).mean(0).max(0)
        p=np.maximum(s[idx]-s[idx,:,:,:1],0.).mean(0).max((0,1))
        R=.7*r+.3*F
        P=.7*p+.3*H
        for use in ('ego','paired','rear'):
            ok=valid.copy()
            if use=='rear' and rear.any():
                # A following vehicle that sustains a recently observed speed must not lose its
                # entire reserve. Evaluate both start delays, keep every holding-feasible option.
                base=g[0,rear]
                ok &= (base>=np.minimum(.30,base[:,:,:1])-1e-6).all((0,1))
            for ablation in (['full','brake','steer','separate'] if use=='rear' else ['direct' if use=='ego' else 'full']):
                val=ok if ablation!='separate' else ok&((ACTIONS[:,0]==0)|(ACTIONS[:,1]==0))
                z=choose(val,R,P,ablation)
                out[label+'_'+use+'_'+ablation]=[int(z),float(R[z]),float(P[z]),float(R[0]),round(float(g[0,rear,:,z].min(initial=99.)),4)]
    return out
