"""One-dimensional specialization of the paired threshold rule, equations 7–9.

Only current speeds, two observed gaps and commands already sent to the actuator
are visible. The prediction horizon is three seconds, sampled at 50 Hz.
"""
from dataclasses import dataclass
import numpy as np
from solver.paired_braking import ACTIONS, choose
from solver.pairf import distance

DT=.02
HORIZON=3.
REPLAN=20
T=np.arange(1,round(HORIZON/DT)+1)*DT

@dataclass(frozen=True)
class Observation:
    v: float
    front_v: float
    rear_v: float
    gf: float
    gr: float
    accel: float
    pending: tuple

def step(v,a,command):
    anew=a+np.clip(command-a,-20*DT,20*DT)
    vnew=np.maximum(v+anew*DT,0)
    return .5*(v+vnew)*DT,vnew,anew

def predict(obs):
    """Two front and three rear hypotheses, shared within each action contrast."""
    front=obs.gf+distance(obs.front_v,-np.array([0.,6.])[:,None],T)
    tau=np.array([.4,1.2,HORIZON])[:,None]
    rear=-obs.gr+obs.rear_v*np.minimum(tau,T)+distance(obs.rear_v,-6.,np.maximum(T-tau,0.))
    n=len(obs.pending)
    assert 0<n<len(T)
    x,v,a=0.,obs.v,obs.accel
    executed=[]
    for cmd in obs.pending:
        dx,v,a=step(v,a,cmd)
        x+=dx
        executed.append(x)
    bound=20.*T[:-n]
    acc=a+np.clip(-ACTIONS[:,None]-a,-bound,bound)
    speed=np.maximum(0.,v+DT*np.cumsum(acc,axis=1))
    after=x+DT*(np.cumsum(speed,axis=1)+.5*(v-speed))
    paths=np.concatenate([np.broadcast_to(executed,(len(ACTIONS),n)),after],axis=1)
    return (front[None]-paths[:,None]).min(-1),(paths[:,None]-rear[None]).min(-1)

def select(obs,mode):
    if mode=='driver':
        return 0.,{},[]
    if mode=='ttc':
        ttc=obs.gf/max(1e-7,obs.v-obs.front_v)
        return (6. if ttc<=1.5 else 0.),dict(ttc=ttc),[]
    front,rear=predict(obs)
    values=[]
    for d in [0.,.30]:
        pairs=[front,rear] if mode!='front' else [front]
        tests=[x<=d for x in pairs]
        risk=np.column_stack([x.mean(axis=1) for x in tests])
        harm=np.column_stack([(x&~x[:1]).mean(axis=1) for x in tests])
        # One known actuator delay per replay. Aggregate contacts with the
        # project's operator, retaining sample-level transitions.
        c=choose(risk[None],added=harm[None])
        values.append((c['risk'][0],c['transfer']))
    F,H=np.mean(np.array(values),axis=0)
    ok=F<=.05
    if ok[0]:
        candidates=np.arange(4)==0
    elif (ok[:2]).any():
        candidates=ok&(ACTIONS<=2.)
    elif ok.any():
        candidates=ok
    else:
        candidates=F<=F.min()+.02
    cost=.008*(ACTIONS/6)**2
    r=int(np.where(candidates,F+cost,np.inf).argmin())
    feasible=candidates&(F<=F[r])
    k=int(np.where(feasible,F+cost+H,np.inf).argmin()) if mode!='noH' else r
    log=[dict(brake=b,F=f,H=h,eligible=int(ok),nominal=int(j==r),chosen=int(j==k))
         for j,(b,f,h,ok) in enumerate(zip(ACTIONS,F,H,feasible))]
    return ACTIONS[k],dict(F0=F[0],F=F[k],H=H[k]),log
