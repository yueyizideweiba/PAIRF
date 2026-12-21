"""Additional ablations of the same planner, preserving the original frozen implementation."""
import inspect
from pathlib import Path
import controller, carla21
import numpy as np
from choice15c import choose15

def select(F,valid,mild,cost,base,e,h,w,include_increment):
    # Same candidate ranking, modified response aggregation only.
    if KIND=='instant_mean':valid=valid&(controller.LAG==0)
    elif KIND.startswith('instant'):
        valid=valid&(controller.LAG==0)
        return controller.select(F,valid,mild,cost,base,e,h,w,include_increment=KIND!='instant_off')
    _,r=choose15(F,valid,mild,cost,base,F*0,F*0,'solo')
    ok=valid & (~(valid&mild&(F<=.05)).any(1)[:,None] | mild)
    ok&=(F<=F[:,r])&~((e[:,:,:,:3]>=1.)&(e[:,:,r,:3]<1.)).any((1,3))
    if F[0,r[0]]>.05:ok&=(np.arange(F.shape[1])==r[0])[None]
    N=np.minimum(e[:,:,:,3:],h[:,:,:,3:]).max(-1).mean(1)
    x=np.maximum(0.,e[:,:,:,3:]-h[:,:,:,3:]).max(-1)
    P=x.mean(1) if KIND.endswith('mean') else x.max(1)
    k=np.where(ok,F+cost+N+P,np.inf).argmin(1)
    assert ok[0,r[0]] and ok[0,k[0]]
    return k,r,N,P

def rollout(history,nominal,mode):
    global KIND
    KIND=mode
    return planner(history,nominal,mode)

if __name__=='__main__':
    globals().update({k:v for k,v in vars(controller).items() if k in ['DELAYS','BRAKES','LAG','follow','length']})
    exec(inspect.getsource(controller.planner),globals())
    carla21.planner=rollout
    env=vars(carla21)
    src=Path(carla21.__file__).read_text().split("if __name__=='__main__':")[1]
    exec('if True:'+src,env)
