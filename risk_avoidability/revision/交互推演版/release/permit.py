"""Vehicle-side driving laws. The planner is called for vehicle E only.
R and T observe their own leader. They do not see the ego command or other routes."""
import numpy as np
from roads27 import axis
from predict27 import maxgap
from controller import length

def can_resume(roads,pos,speed):
    # Compare the ego acceleration envelope and subsequent traversal with
    # constant speed along every external route. Do not read simulated futures.
    t=np.arange(1,61)*.1
    paths=[]
    for accel in [1.,1.8,2.6]:
        v=speed[0]
        time=np.clip((8.-v)/accel,0,t)
        paths.append(axis(roads[0],pos[0]+v*time+.5*accel*time**2+max(v,8.)*(t-time)))
    ego=np.moveaxis(np.stack(paths),-1,0)
    for j in range(3,len(roads)):
        peer=axis(roads[j],pos[j]+speed[j]*t).T
        if maxgap(*ego,*peer).min()<1.:
            return False
    return True

def drive(gap,delta,br,velocity,desired,law):
    # Three background types. Only the fixed braked response in predict27
    # is used in the planner, independently of the type used here.
    if law=='lin':
        a=.46*(gap-2.3-velocity*.83)-.92*delta-.32*br
    elif law=='sat':
        vdes=desired*(np.tanh((gap-6.0)/5.)+np.tanh(1.2))/(1.+np.tanh(1.2))
        a=.66*(vdes-velocity)-.96*delta-.1*br
    else:raise ValueError(law)
    return float(np.clip(min(1.25*(desired-velocity),a),-5.,2.))
