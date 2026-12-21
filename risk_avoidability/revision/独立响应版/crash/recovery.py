"""Post hoc maneuver reserve on the recorded-accident sample.

This is a longitudinal test of the effect of one lost decision, not a guarantee
or a substitute for the controllability analysis in the four-car simulator.
"""
from itertools import product
import numpy as np
import pandas as pd
from brake import REPLAN,DT,step,select
from reserve import Authority,DriverSensor,Stream
from replay import simulate,events,save
from continuation import corridor

class Recover(Authority):
    def __init__(self,state):
        super().__init__(state,gate=True,trend=False)

    def __call__(self,obs,mode):
        # Once control has transferred, keep the original synchronized queue.
        if self.active:
            return super().__call__(obs,mode)
        a=float(np.clip(self.state.acc,0.,2.)) if np.isfinite(self.state.acc) else 0.
        v=obs.v
        gap=obs.gf
        x=0.
        wait=REPLAN+len(obs.pending)
        for j in range(wait+1000):
            dx,v,a=step(v,a,a if j<wait else -6.)
            x+=dx
            if v==0.:
                break
        # Lead vehicle assumed to brake immediately at 6 m/s².
        reserve=gap+obs.front_v**2/12.-x
        self.trend=reserve<.3
        b,score,candidates=super().__call__(obs,mode)
        if not b and self.trend:
            # If the accelerating-driver stress model saturates every choice,
            # retain the braking request made by the original nominal model.
            self.trend=False
            b,score,candidates=super().__call__(obs,mode)
        self.trend=False
        return b,score,candidates

def run():
    summary=[]
    rows=[]
    traces=[]
    proposals=[]
    for event,q in events()[0].items():
        for delay in (.7,1.1):
            state=DriverSensor()
            s,d,l=simulate(Stream(q,state),delay=delay,policy=Recover(state))
            summary.append(dict(event=event,**s))
            traces.append(d.assign(event=event,delay=delay))
            proposals.append(l.assign(event=event,delay=delay))
            for response,b in product((.4,.8,1.2,1.6),(2.,4.,6.)):
                detail=corridor(d,delay,response,b)
                rows.append(dict(event=event,delay=delay,rear_response=response,rear_limit=b,**detail))
    summary=pd.DataFrame(summary)
    results=pd.DataFrame(rows)
    save(summary,'recovery')
    save(results,'recovery_stops')
    save(pd.concat(traces),'recovery_traces')
    save(pd.concat(proposals),'recovery_choices')
    print(summary[['event','delay','min_front','min_rear','front_stop_residual','rear_at_12']].round(3).to_string(index=False))
    print(results.groupby(['event','delay'])[['front','rear','overlap']].sum().to_string())

if __name__=='__main__':
    run()
