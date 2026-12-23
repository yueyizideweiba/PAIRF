"""Resolve fully saturated approach scores with a minimum-gap criterion."""
import numpy as np
from dataclasses import replace
from brake import ACTIONS, predict
from recovery import Recover


class Deficit(Recover):
    def __call__(self,obs,mode):
        if self.active:
            return super().__call__(obs,mode)
        b,s,d=super().__call__(obs,mode)
        a=float(np.clip(self.state.acc,0.,2.))
        if not b or not np.isfinite(a) or a<=0.:
            return b,s,d
        # The existing takeover gate must already be open. Project both
        # actuator initializations under a persisting positive acceleration.
        front,rear=predict(replace(obs,accel=a,pending=(a,)*len(obs.pending)))
        if not np.all(front<=0.):
            return b,s,d
        # A contact indicator cannot rank actions in this case. Maximize the
        # worst signed front gap with no added contact or lost buffer behind,
        # considering both coasting and sustained acceleration until takeover.
        fr,rr=predict(obs)
        j=int(np.flatnonzero(ACTIONS==b)[0])
        safe=(ACTIONS>=b)
        for x in (rear,rr,fr):
            for distance in (0.,.30):
                safe&=~np.any((x<=distance)&(x[j]>distance),axis=1)
        gaps=np.where(safe,front.min(axis=1),-np.inf)
        k=int(np.argmax(gaps))
        return ACTIONS[k],dict(s,nominal=b,deficit=gaps[k]),[]

if __name__=='__main__':
    from trend_guard import main
    main(Deficit,'deficit')
