"""PAIRF longitudinal receding-horizon filter for three-car, single-lane simulations.

Inputs contain only the latest states and commands already in the ego actuator.
Net gaps are measured between bumpers. A positive output means braking.
"""
import numpy as np
from .paired_braking import ACTIONS

def distance(v,a,t):
    """Constant acceleration, truncated at zero speed."""
    t=np.minimum(t,np.where(a<0,v/np.maximum(-a,1e-12),np.inf))
    return (v+.5*a*t)*t

def margins(speed,gaps,accel,rear_accel,pending,*,step=.02,horizon=3.,rear_delay=.8,limit=6.,jerk=20.):
    """Predict minimum remaining front and rear space for the four actions.

    Pending is [batch, delay_steps], in signed m/s^2. Future neighbor behavior
    is a stress scenario, not a forecast of the hidden simulation inputs.
    """
    speed,gaps,accel,rear_accel,pending=map(lambda a:np.asarray(a,dtype=float),(speed,gaps,accel,rear_accel,pending))
    n=len(speed)
    if (speed.shape!=(n,3) or gaps.shape!=(n,2) or accel.shape!=(n,) or rear_accel.shape!=(n,)
        or pending.ndim!=2 or pending.shape[0]!=n or step<=0 or horizon<=pending.shape[1]*step
        or rear_delay<0 or jerk<=0 or limit<=0 or (speed<0).any()
        or not all(np.isfinite(x).all() for x in [speed,gaps,accel,rear_accel,pending])):
        raise ValueError('Invalid longitudinal state or queue')
    count=int(round(horizon/step))
    t=np.arange(1,count+1)*step
    u=speed[:,1:2]
    front=gaps[:,:1]+distance(u,-limit,t)
    a=rear_accel[:,None].clip(-limit,0)
    r=speed[:,2:3]
    rear=-gaps[:,1:]+distance(r,a,np.minimum(t,rear_delay))+distance(
            np.maximum(r+a*rear_delay,0),-limit,np.maximum(t-rear_delay,0))
    # Follow the existing queue exactly including the jerk-limited ramp. All
    # four alternatives share this segment, for which no new command can act.
    x=np.zeros(n);v=speed[:,0];a=accel
    for j,cmd in enumerate(pending.T):
        a=a+(cmd-a).clip(-jerk*step,jerk*step)
        w=np.maximum(v+a*step,0)
        x+=(v+w)*(.5*step)
        v=w
    h=pending.shape[1]
    offset=-ACTIONS[None,:]-a[:,None]
    ramp=jerk*(t[:count-h])
    a=a[:,None,None]+np.clip(offset[:,:,None],-ramp,ramp)
    w=(v[:,None,None]+step*np.cumsum(a,-1)).clip(min=0)
    s=x[:,None,None]+step*(np.cumsum(w,-1)+.5*(v[:,None,None]-w))
    return (front[:,None,h:]-s).min(-1),(s-rear[:,None,h:]).min(-1)

def filter_brake(nominal,front,rear,reserve=1.):
    """Project a PAIRF proposal onto the actions meeting both gap floors."""
    b=np.asarray(nominal)
    cushion=np.minimum(front,rear)
    possible=cushion>=reserve
    cost=np.where(possible,abs(ACTIONS[None]-b[:,None]),np.inf)
    return ACTIONS[np.where(possible.any(1),cost.argmin(1),cushion.argmax(1))]
