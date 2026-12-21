"""Identify a shared downstream lane from route topology and test the
gap at a virtual yield point. Never reads a scene label, delay or driver type."""
import numpy as np
from roads27 import axis
from controller import length

def shared(roads):
    x=np.arange(0.,65.,.25)
    y=np.arange(-20.,110.,.25)
    a=axis(roads[0],x)
    result=[]
    for j in range(3,len(roads)):
        b=axis(roads[j],y)
        d=np.square(a[:,None,:2]-b[None,:,:2]).sum(2)
        k=d.argmin(1)
        mask=(d[np.arange(len(a)),k]<1.) & (np.cos(a[:,2]-b[k,2])>.94)
        # At least 12 m with nearly parallel headings and <1 m separation.
        for start in np.flatnonzero(mask):
            if start+48<len(x) and mask[start:start+49].all():
                result.append((j,x[start],y[k[start]]))
                break
    return result
def protect(lines,pos,v):
    for j,x,y in lines:
        de=x-pos[0];do=y-pos[j];speed=v[0];peer=v[j]
        if de<=0 or do< -length-1. or peer<.5:continue
        # During the approach reserve 1.5 s and space for vehicle clearance.
        # A vehicle reaching from behind during the following 6.5 s must not
        # be cut off at the merge. Allow for loss of speed in the turn.
        te=de/max(.5,speed);to=max(0.,do)/peer
        gap=(to-te)*peer
        if gap>length+1.5*peer+6.5*max(0.,peer-.8*speed):continue
        if speed<.15:return 1.
        target=max(1.,de-1.5*length)
        demand=(speed*speed)/(2*target)
        if demand>.48:return min(4.,np.ceil(2*demand)/2)
        # Coasting here is allowed but any throttle request is vetoed.
        return 0.
    return None
