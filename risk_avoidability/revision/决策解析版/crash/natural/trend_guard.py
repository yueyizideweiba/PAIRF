"""Development check: avoid missing the last opportunity to brake in slow traffic.

This policy observes current acceleration, its previous sample and the same
relative state used by the original longitudinal planner. No timing, event
label, future radar return or hidden rear control parameter enters selection.
"""
from dataclasses import replace
from itertools import product
import numpy as np
import pandas as pd
from brake import DT, REPLAN, predict, select
from recovery import Recover
from reserve import DriverSensor, Stream
from replay import simulate, save
from source import events
from check_extra import screen_nears
from audit_reserve import added
from reactive import configs
from truncation import trial


class TrendGuard(Recover):
    def __init__(self,state):
        super().__init__(state)
        self.prev=None

    def __call__(self,obs,mode):
        if self.active:
            return super().__call__(obs,mode)
        a=self.state.acc
        if not np.isfinite(a):
            a=0.
        jerk=0. if self.prev is None else max(0.,(a-self.prev)/(REPLAN*DT))
        self.prev=a
        if a>0. and obs.v>obs.front_v:
            # If an observed rise in acceleration persists for one decision
            # period, how much room remains when the next brake could arrive?
            t=np.arange(1,1+REPLAN+len(obs.pending))*DT
            trend=np.clip(a+jerk*np.minimum(t,REPLAN*DT),0.,2.)
            late=replace(obs,accel=a,pending=tuple(trend))
            # One-period bounded extrapolation applied only in human mode.
            last=predict(late)[0][-1,1]
            if last<.30:
                early=replace(obs,accel=a,pending=tuple(trend[:-REPLAN]))
                b,s,d=select(early,mode)
                if b>0.:
                    self.active=True
                    self.free=len(obs.pending)-REPLAN
                    return b,s,d
        return super().__call__(obs,mode)


def main(algorithm=TrendGuard,prefix="trend_guard"):
    cases=events()[0]
    near=screen_nears()[0]
    extra=added(near)
    out=[]
    for group,z in [('crash',cases),('near',near),('extra',extra)]:
        for e,q in z.items():
            for delay in (.7,1.1):
                sense=DriverSensor()
                s,d,_=simulate(Stream(q,sense),delay=delay,policy=algorithm(sense))
                out.append(dict(event=e,group=group,delay=delay,min_front=s['min_front'],
                                min_rear=s['min_rear'],sent=s['sent'],active=s['active'],
                                request=d.command.max(),overlap=min(s['min_front'],s['min_rear'])<=0.))
    out=pd.DataFrame(out)
    save(out,prefix+'_logged')
    print(out.round(3).to_string(index=False))
    result=[]
    for e,q in cases.items():
        pulse=q[(q.t>=0)&(q.acc<=-3.)].iloc[0]
        for early,carry in product((False,True),repeat=2):
            tag=q[q.sync<pulse.sync] if early else q
            for idx,cfg in enumerate(configs()):
                for delay,backup in product((.7,1.1),(False,True)):
                    s=trial(tag,cfg,delay,backup,prefix,carry)
                    result.append(dict(event=e,config=idx,early=early,carry=carry,end=tag.t.iat[-1],
                                       delay=delay,mode=prefix,backup=backup,**s))
    result=pd.DataFrame(result)
    save(result,prefix)
    totals=result.groupby(['early','carry','delay','backup']).agg(
        n=('event','count'),overlap=('overlap','sum'),front=('front','sum'),
        rear=('rear','sum'),min_front=('min_front','min'),min_rear=('min_rear','min'))
    print(totals.round(3).to_string())
    save(totals.reset_index(),prefix+'_summary')


if __name__=='__main__':
    main()
