"""Terminal follow-up, outside the measured event. No branch is a second accident.

After the last reliable return the lead car stops in place. The following car
retains speed until its own response time, then brakes with its own limit.
No response depends on which ego controller was used.
"""
from itertools import product
import numpy as np
import pandas as pd
from brake import step,DT,REPLAN
from replay import simulate,save,events
from reserve import Authority,Stream,DriverSensor

def corridor(d,delay,response,b):
    end=d.iloc[-1]
    assert end.active
    # Rebuild the latency queue from the issued commands at 10 Hz.
    lag=round(delay/DT)
    issued=np.repeat(d.command.to_numpy()[:-1],round(.1/DT))
    pending=-issued[-lag:]
    t0=round(end.t/DT)
    next_tick=REPLAN-t0%REPLAN
    commands=np.r_[pending,np.full(next_tick,-end.command),np.full(round(6./DT),-6.)]
    x=0.
    v=end.v
    a=end.a
    rear=-end.rear_gap
    speed=end.rear_v
    amin=end.front_gap
    bmin=end.rear_gap
    onset_f=onset_r=np.nan
    for i,cmd in enumerate(commands):
        dx,v,a=step(v,a,cmd)
        x+=dx
        reaction=(-b if i>=round(response/DT) else 0.)
        speed_next=max(0.,speed+reaction*DT)
        rear+=.5*(speed+speed_next)*DT
        speed=speed_next
        gf=end.front_gap-x
        gr=x-rear
        if gf<=0 and np.isnan(onset_f):
            onset_f=(i+1)*DT
        if gr<=0 and np.isnan(onset_r):
            onset_r=(i+1)*DT
        amin=min(amin,gf)
        bmin=min(bmin,gr)
        if v==0. and speed==0.:
            break
    assert v==0 and speed==0
    return dict(residual_front=amin,residual_rear=bmin,ego_distance=x,front_time=onset_f,
                rear_time=onset_r,stop_time=(i+1)*DT,front=int(amin<=0),rear=int(bmin<=0),
                overlap=int(min(amin,bmin)<=0))

def run():
    data=[]
    for e,q in events()[0].items():
        for mode,lag in product(('pairf','gate','gate_trend'),(.7,1.1)):
            state=DriverSensor()
            s,d,_=simulate(Stream(q,state),delay=lag,
                           policy=None if mode=='pairf' else Authority(state,True,mode=='gate_trend'))
            for response,b in product((.4,.8,1.2,1.6),(2.,4.,6.)):
                detail=corridor(d,lag,response,b)
                assert abs(s['front_stop_residual']-detail['residual_front'])<1.e-8
                data.append(dict(event=e,mode=mode,delay=lag,rear_response=response,rear_limit=b,**detail))
    df=pd.DataFrame(data)
    save(df,'continuation')
    sums=df.groupby(['event','delay','mode'])[['front','rear','overlap']].sum()
    print(sums.to_string())
    save(sums.reset_index(),'continuation_summary')
if __name__=='__main__':
    run()
