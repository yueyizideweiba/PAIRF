"""Independent route-following agents. No ego commands enter this module."""
import numpy as np
from layout import axis,coord
from math import hypot,sin,cos
BASE=4.79178
def driving(i,refs,obs,now,cruise,law,van):
    """Anisotropic observation, longitudinal response and intersection yielding.
    Returns signed acceleration and a recorded cause, independent of actor index."""
    pos,v,cars,ped=obs
    p=pos[i]
    u=v[i]
    T=np.arange(0.,4.01,.2)
    subject=axis(refs[i],p+max(2,u)*T)
    # Follow any leader already occupying this lane, including after a merge.
    # Find potential intersections on each observed route independently.
    want=min(1.7,1.5*(cruise-u))
    cause='free'
    for j,s in enumerate(pos):
        if i==j or hypot(*(cars[j,:2]-cars[i,:2]))>43:continue
        t,off=coord(refs[i],*cars[j,:2])
        gap=t-p-BASE-(.56 if j==van else 0.)
        if abs(off)<1.69 and -BASE/2 < gap < 45 and cos(cars[j,2]-axis(refs[i],t)[2])>.74:
            dv=u-v[j]
            if law=='acc':request=.42*(gap-2.-1.4*u)-1.14*dv
            elif law=='idm':
                desire=2.+max(0.,1.25*u+u*dv/4.2)
                request=1.65*(1.-(u/cruise)**4-(desire/max(gap,.1))**2)
            else:
                safe=max(0.,(max(0.,(3.9**2+6.4*(gap-1.7)+v[j]**2)))**.5-3.9)
                request=1.25*(safe-u)
            if request<want:want,cause=request,'follow%d'%j
            continue
        if v[j]<.35:continue
        peer=axis(refs[j],s+v[j]*T)
        dist=(subject[:,0]-peer[:,0])**2+(subject[:,1]-peer[:,1])**2
        # An adjacent car that follows its own parallel lane is not a conflict.
        # Propagate observed lateral heading for the first second of a cut-in.
        a=axis(refs[j],s)[2]
        _,drift=coord(refs[j],*cars[j,:2])
        shift=drift+np.minimum(T,1.)*np.clip(v[j]*sin(cars[j,2]-a),-2.5,2.5)
        peer[:,0]-=shift*np.sin(peer[:,2]);peer[:,1]+=shift*np.cos(peer[:,2])
        dx,dy=(subject[:,:2]-peer[:,:2]).T
        align=np.abs(np.cos(subject[:,2]-peer[:,2]))
        w=np.abs(np.sin(subject[:,2]-peer[:,2]))
        hit=np.ones(len(T),bool)
        for q in (subject[:,2],peer[:,2]):
            hit&=np.abs(dx*np.cos(q)+dy*np.sin(q))<2.4*(1+align)+1.08*w+.45
            hit&=np.abs(dx*np.sin(q)-dy*np.cos(q))<1.08*(1+align)+2.4*w+.45
        if not hit.any():continue
        first=int(np.argmax(hit))
        r=peer[first,:2]-subject[first,:2]
        ahead=r[0]*cos(subject[first,2])+r[1]*sin(subject[first,2])
        phi=cos(peer[first,2]-subject[first,2])
        if phi>.74 and ahead<0:continue
        # Road users already in the crossing zone have priority. For the
        # opposing through stream keep priority until the conflict is imminent.
        q=min(first+4,len(T)-1)
        if phi<-.7 and abs(cars[i,2]-subject[q,2])<.18 and first>=5:continue
        if phi<-.7 and np.sqrt(dist.min())>3.2:continue
        # Priority traffic may proceed until another car is one second
        # away from contact. The same test applies to all background actors.
        if phi<.74 and first>5 and ahead<1.:continue
        brake=u*u/(2*max(.4,T[first]*max(2.,u)))
        if -brake<want:want,cause=-brake,'conflict%d'%j
    # Short-distance emergency response uses current local physical observations.
    pos0,v0,xy0,_=now
    for j in range(len(v0)):
        if i==j:continue
        dx,dy=xy0[j,:2]-xy0[i,:2]
        yaw=xy0[i,2]
        if abs(-dx*sin(yaw)+dy*cos(yaw))>1.85:continue
        gap=dx*cos(yaw)+dy*sin(yaw)-BASE
        if -2.2 <gap<max(.75,(v0[i]-v0[j])*.72) and want>-6.:
            want,cause=-6.,'urgent%d'%j
    return float(np.clip(want,-6,1.7)),cause
