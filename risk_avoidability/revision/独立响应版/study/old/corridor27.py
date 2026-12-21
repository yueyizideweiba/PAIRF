"""Separate stress test of driver's response over the time before ego can
revise the first command. No route ID, law, lag or case label is passed in."""
import inspect, sys
import branch27 as b
from aligned27 import aligned_nominal_model,KINDS,MODES
import numpy as np
def reachable(history, ps, ref, lag):
    # Don't use final-time back extrapolation. Measure the swept longitudinal
    # margin while the steering command or the follower's delay is active.
    # Assumption for short-horizon protection: follower bounded by 2.2 m/s²,
    # speed ceiling is the largest speed observed in the entire prefix.
    horizon=5.-.04*(history.shape[1]-41)
    timeline=.04*(1.+np.arange(75))[None,:]
    duration=np.minimum(horizon,np.maximum(1.12+.04*lag,2.12))
    vr=history[:,-1,2,2:3]
    vmax=history[:,:,2,2].max(1,keepdims=True)
    acc=np.minimum(timeline,np.maximum(0.,vmax-vr)/2.2)
    forward=acc*(vr+1.1*acc)+vmax*(timeline-acc)
    gap=(history[:,-1,0,0]-history[:,-1,2,0])[:,None,None]+ps[0]-forward[:,None,:]
    eproject=2.3*np.abs(np.cos(ps[2]))+.925*np.abs(np.sin(ps[2]))
    opening=((gap-eproject-2.3>.30)|(timeline[:,None,:]>duration[:,None,None])).all(2)
    # Only allow changes whose sign is consistent with the nominal steering.
    # A rolling brake increase cannot exceed a single step.
    col=np.arange(28)[None,:]
    left=(col//4)%2
    r=ref[:,None]
    same_side=((col<4)&(r<4))|((col>=4)&(r>=4)&(left==(r//4)%2))
    delta=col%4-r%4
    return opening&same_side&(delta>=0)&(delta<=1)

def activate():
    aligned_nominal_model()
    src=inspect.getsource(b.control_factory)
    start=src.index('            col=np.arange')
    end=src.index('            ok[i,r]=True')
    code=src[:start]+'''            lag=np.where((ev.lag_ticks>=0)&(ev.lag_ticks<=31),ev.lag_ticks,18)
            ok[other] &= reachable(hist,ps,r,lag)[other]
'''+src[end:]
    module=dict(vars(b),reachable=reachable)
    exec(compile(code,'swept-protection','exec'),module)
    b.s.closure=module['control_factory']
if __name__=='__main__':
    activate()
    tag,part,parts,n,seed,*modes=sys.argv[1:]
    assert modes==MODES
    for j,k in enumerate(KINDS[:8]):
        if j%int(parts)==int(part):
            b.s.run(tag,k,int(seed)+761*j,int(n),True,modes)
