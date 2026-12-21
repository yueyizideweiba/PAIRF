"""Causal braking overlay on a logged 100-Car NDS trajectory.

A run ends at the first close radar return in the original log. All branches
have the same physical neighbors. Only the ego vehicle has closed-loop control.
"""
from pathlib import Path
from collections import deque
from itertools import product
import numpy as np
import pandas as pd
from source import events
from brake import DT,REPLAN,Observation,select,step

HERE=Path(__file__).resolve().parent
MODES=('driver','ttc','coast','front','noH','pairf')

def simulate(q,mode='pairf',delay=.7,offset=0.,dv=0.,start=0.,policy=None):
    lag=round(delay/DT)
    assert abs(lag*DT-delay)<1e-9
    queue=deque([None]*lag)
    planner=policy or select
    x=record=0.
    actual=None
    v=a=0.
    xr_prev=None
    last_v=None
    first_sent=first_active=np.nan
    logs=[]
    plans=[]
    last_b=0.
    for sample,row in enumerate(q.itertuples()):
        # 'sync' is the 10 Hz sample number, 'time' is logged for jitter checks.
        # No arrays of future observations are made available to the policy.
        if last_v is not None:
            record+=.05*(row.v+last_v)
        if actual is None:
            v,x=row.v,record
        last_v=row.v
        gf_sensor=row.gF+offset
        vf=max(row.vF+dv,0.)
        xf=record+gf_sensor
        missing=np.isnan(row.gR)
        if missing:
            xr=xr_prev+.1*vr
        else:
            vr=max(0.,row.vR+dv)
            xr=record-(row.gR+offset)
        xr_prev=xr
        gf,gr=xf-x,x-xr
        tick=round((row.t-start)/DT)
        fresh=tick>=0 and tick%REPLAN==0
        if fresh:
            obs=Observation(v,vf,vr,gf,gr,a,tuple(0. if c is None else c for c in queue))
            last_b,summary,detail=planner(obs,mode)
            plans.extend([dict(t=row.t,**item) for item in detail])
            if last_b>0. and np.isnan(first_sent):
                first_sent=row.t
        logs.append(dict(sync=row.sync,t=row.t,baseline_x=record,baseline_v=row.v,x=x,v=v,
                         a=a,command=last_b,active=int(actual is not None),xf=xf,xr=xr,
                         front_gap=gf,rear_gap=gr,missing_rear=int(missing),lead_v=vf,rear_v=vr,
                         radar_front=gf_sensor,radar_rear=record-xr,replan=int(fresh)))
        if sample==len(q)-1:
            break
        for j in range(round(.1/DT)):
            command=None if np.isnan(first_sent) else -last_b
            queue.append(command)
            cmd=queue.popleft()
            if cmd is None:
                continue
            if np.isnan(first_active):
                first_active=row.t+j*DT
            actual=0. if mode=='coast' else cmd
            dx,v,a=step(v,a,actual)
            x+=dx
    d=pd.DataFrame(logs)
    d=d.loc[d.t>=0]
    s=dict(mode=mode,delay=delay,offset=offset,speed_bias=dv,start=start,end=d.t.iat[-1],
           sent=first_sent,active=first_active if first_active<d.t.iat[-1] else np.nan,
           max_brake=-d.a.min(),end_speed=d.v.iat[-1],end_front=d.front_gap.iat[-1],
           min_front=d.front_gap.min(),min_rear=d.rear_gap.min(),
           brake_commands=int(((d.command>0)&(d.replan>0)).sum()),
           clear30=int(min(d.front_gap.min(),d.rear_gap.min())>.30))
    if mode=='pairf':
        # Terminal certificate only. First hold the current packet until the
        # next control tick, then request 6 m/s² with the unchanged delay.
        remaining=REPLAN-tick%REPLAN
        sequence=list(queue)+[-last_b]*remaining+[-6.]*500
        stop=0.
        for packet in sequence:
            ds,v,a=step(v,a,0. if packet is None else packet)
            stop+=ds
            if v==0.:
                break
        assert v==0.
        s.update(stop_distance=stop,front_stop_residual=gf-stop,
                 rear_lag_limit=(gr-vr*vr/8.)/vr if vr>0 else np.inf,
                 rear_at_12=gr-1.2*vr-vr*vr/8.)
    return s,pd.DataFrame(logs),pd.DataFrame(plans)

def save(df,name):
    df.to_csv(HERE/(name+'.csv'),float_format='%.7f',index=False)

def run():
    cases,screen=events()
    save(screen,'screen')
    summary=[]
    traces=[]
    records=[]
    proposals=[]
    sensitivity=[]
    for event,q in cases.items():
        records.append(q.assign(event=event))
        for mode in MODES:
            s,d,l=simulate(q,mode)
            summary.append(dict(event=event,**s))
            traces.append(d.assign(event=event,mode=mode))
            if len(l):
                proposals.append(l.assign(event=event,mode=mode))
        for delay,shift,bias,start in product((.40,.70,1.10),(-.3,0.,.3),(-.2,0.,.2),(-.4,0.,.1,.2,.3,.4,.8,1.2,1.6,2.)):
            s,_,_=simulate(q,delay=delay,offset=shift,dv=bias,start=start)
            sensitivity.append(dict(event=event,**s))
    save(pd.concat(records),'selected')
    save(pd.concat(traces),'trajectories')
    save(pd.concat(proposals),'decisions')
    save(pd.DataFrame(summary),'summary')
    save(pd.DataFrame(sensitivity),'sensitivity')
    print(pd.DataFrame(summary).round(2).to_string(index=False))
    print(pd.DataFrame(sensitivity).groupby(['event','start']).clear30.sum().to_string())

if __name__=='__main__':
    run()
