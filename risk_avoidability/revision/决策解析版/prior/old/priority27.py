"""Avoid signalling an unplanned yield before crossing-car priority is clear.
Keep the risk of the ego maneuver non-increasing even during steering."""
import sys,inspect,numpy as np
from forward27 import c,b,guards

def allowed(hist,score,ref):
    obs=hist[:,-1]
    ego,cross=obs[:,0],obs[:,3]
    # Rear bumper of the ego has cleared the crossing corridor, or the
    # crossing car is unable to stop before it at a 6 m/s² deceleration.
    clear=ego[:,0]-cross[:,0]>3.225
    committed=cross[:,1]+cross[:,3]**2/12.>=-3.225
    state=(ref!=0)|clear|committed
    return (score<=score[np.arange(len(ref)),ref,None]+1.e-12)&state[:,None]

def init():
    b.metrics=guards.comparisons;b.rank=guards.admissible
    c.aligned_nominal_model()
    src=inspect.getsource(b.control_factory)
    start=src.index('            col=np.arange')
    end=src.index('            ok[i,r]=True')
    src=src[:start]+'''            lag=np.where((ev.lag_ticks>=0)&(ev.lag_ticks<=31),ev.lag_ticks,18)
            ok &= reachable(hist,ps,r,lag)&allowed(hist,F,r)
'''+src[end:]
    ns=dict(vars(b),allowed=allowed,reachable=c.reachable)
    exec(compile(src,'priority','exec'),ns)
    b.s.closure=ns['control_factory']
if __name__=='__main__':
    init()
    tag,part,parts,n,seed,*modes=sys.argv[1:]
    for j,k in enumerate(c.KINDS[:8]):
        if j%int(parts)==int(part):
            b.s.run(tag,k,int(seed)+761*j,int(n),True,modes)
