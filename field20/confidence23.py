"""Observed response check. No re-selection until the measured following response
is consistent with delayed IDM. Uses only observations through the current tick."""
from transfer21 import *
orig_world=a.world
def compatible(prefix):
    # Fit constant response delay 0..1.24 s from the first detectable response.
    # A pre-response stationary speed is not evidence of model fit.
    n,L=prefix.shape[:2]
    if L<3:return np.zeros(n,bool)
    rear=prefix[:,:,2,2]
    obs=np.diff(rear,axis=1)/.04
    moving=abs(obs)>.15
    j=moving.argmax(1)
    e=prefix[:,:-1,0];f=prefix[:,:-1,1];r=prefix[:,:-1,2]
    lead=np.where(((e[:,:,0]>r[:,:,0])&(abs(e[:,:,1])<1.85))[:,:,None],e,f)
    speed=r[:,:,2]; dv=speed-lead[:,:,2]
    distance=np.maximum(1.,lead[:,:,0]-r[:,:,0])
    u=speed/np.maximum(.5,rear[:,:1])
    req=10.+1.5*speed+speed*dv/np.sqrt(60.)
    pred=np.clip(3.*(1-u**4-(req/distance)**2),-6,3)
    # A persistently saturated brake cannot distinguish follower laws.
    # Exclude observations with unresolved leader selection.
    lag=np.arange(L-1)[None,:]-j[:,None]
    fit=np.take_along_axis(pred,lag.clip(min=0),1)
    good=(lag>=0)&(speed>.5)
    err=np.sqrt(np.sum(good*(obs-fit)**2,1)/np.maximum(good.sum(1),1))
    informative=(good&(abs(fit)<5.85)&(abs(fit)>.15)).sum(1)
    return moving.any(1)&(j<=31)&(informative>=4)&(err<=.15)
def confidence(o,p,v,prefix):
    F,e,h,w=orig_world(o,p,v,prefix)
    # Identical constant background estimates mask all unverified branches.
    # Ego scores are untouched, hence the selector falls back to ego-only.
    reject=~compatible(prefix)
    e[reject,:,:,3:]=0
    return F,e,h,w
a.world=confidence
def setup(k):
    if k in families:a.trial17=a.unseen17=simulator()
    else:select_environment(k)
more=[('outside',k,8932459+683*j,1152) for j,k in enumerate(families)]
previous=[('final',k,5190161+71*j,768) for j,k in enumerate(families+['restart','resume','aware','cross','reveal','watch','courtesy','queue','commit','cautious'])]
independent=[('audit',k,3017747+103*j,768) for j,k in enumerate(families+['restart','resume','aware','cross','reveal','watch','courtesy','queue','commit','cautious'])]
modes=['bufferreservecheck'+x for x in ('','plain','raw')]
if __name__=='__main__':
    # Final audit and shifted-environment regression first.
    batch=independent+more+previous
    for tag,kind,s,n in batch[int(sys.argv[1])::int(sys.argv[2])]:
        setup(kind)
        run(tag,kind,s,n,modes+(['hold','solo'] if tag=='audit' else []))
