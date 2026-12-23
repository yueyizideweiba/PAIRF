"""Hybrid check from a real event prefix, with an independently reacting follower.

The hidden response parameters are used only by the environment. The controller
sees the two current speeds and gaps, own speed and outstanding packets. Lead
motion comes from a reconstruction until the last near return, then its position
is assumed constant. Beyond the record, the same ego rule keeps replanning.
"""
from dataclasses import dataclass,asdict
from collections import deque
from itertools import product
import numpy as np
import pandas as pd
from brake import DT,REPLAN,Observation,select,step
from reserve import DriverSensor
from recovery import Recover
from source import events
from replay import save

@dataclass(frozen=True)
class Driver:
    law:str
    lag:float
    headway:float
    maximum:float
    see_two:bool

def follow(w,config):
    """Follow own desired speed and headway, with an independent time lag."""
    v,g,u,d,f=w
    def target(gap,leader_v):
        # The same free speed is used throughout the low-speed queue.
        h=config.headway
        if config.law=='idm':
            a,b=1.4,2.
            star=1.5+max(0.,h*v+v*(v-leader_v)/(2*np.sqrt(a*b)))
            return a*(1.-(v/10.)**4-(star/max(.1,gap))**2)
        # A braking-distance law. Solve for current safe speed V such that
        # h*V + V²/(2*b) <= gap - reserve + u²/(2*b), then track V.
        b=3.
        safe=-b*h+np.sqrt((b*h)**2+leader_v**2+2*b*max(0.,gap-1.5))
        return (min(10.,max(0.,safe))-v)/.6
    demand=target(g,u)
    if config.see_two:
        demand=min(demand,target(g+d+4.6,f))
    return np.clip(demand,-config.maximum,1.4)

def run_case(q,config,delay,mode,extra=6.):
    lag=round(delay/DT)
    queue=deque([None]*lag)
    sensor=DriverSensor()
    policy=Recover(sensor) if mode=='recover' else None
    z=q[q.t>=0].reset_index(drop=True)
    end=z.t.iat[-1]
    # Use only the rear radar state at the annotation onset. Neither the
    # actual future rear speeds nor rear distances are passed to the loop.
    xr=-z.gR.iat[0]
    vr=max(0.,z.vR.iat[0])
    ar=0.
    memory=deque(maxlen=round(config.lag/.1)+1)
    applied=False
    first=np.nan
    b=0.
    logs=[]
    record=x=0.
    a=0.
    v=z.v.iat[0]
    last=v
    vf=xf=0.
    for i in range(round((end+extra)*10)+1):
        t=i*.1
        if i<len(z):
            row=z.iloc[i]
            if i:
                record+=.05*(row.v+last)
            last=row.v
            xf=record+row.gF
            vf=max(0.,row.vF)
            if not applied:
                v,x=row.v,record
                sensor.acc=row.acc
        else:
            vf=0.
            if not applied:
                x+=.1*v
                sensor.acc=0.
        g,r=xf-x,x-xr
        memory.append((vr,r,v,g,vf))
        ar_target=follow(memory[0],config)
        if i*round(.1/DT)%REPLAN==0:
            obs=Observation(v,vf,vr,g,r,a,tuple(0. if u is None else u for u in queue))
            if policy is not None:
                b=policy(obs,'pairf')[0]
            else:
                b=select(obs,mode)[0]
            if b>0. and np.isnan(first):
                first=t
        logs.append(dict(t=t,xe=x,xf=xf,xr=xr,ve=v,vf=vf,vr=vr,gf=g,gr=r,
                         command=b,ego_accel=a,rear_accel=ar,rear_target=ar_target))
        if g<=0. or r<=0.:
            break
        for j in range(round(.1/DT)):
            packet=queue.popleft()
            queue.append(None if np.isnan(first) else -b)
            if packet is not None:
                applied=True
                dx,v,a=step(v,a,packet)
                x+=dx
            ar+=float(np.clip(ar_target-ar,-10.*DT,10.*DT))
            speed=max(0.,vr+ar*DT)
            xr+=.5*(vr+speed)*DT
            vr=speed
    df=pd.DataFrame(logs)
    obs=df[df.t<=end+1.e-5]
    sf=df[df.gf<=0.]
    sr=df[df.gr<=0.]
    audited=dict(n=len(df),sent=first,min_front=df.gf.min(),min_rear=df.gr.min(),
                 log_end=end,observed_front=obs.gf.min(),observed_rear=obs.gr.min(),
                 overlap=int(bool(len(sf)+len(sr))),pair='EF' if len(sf) else ('ER' if len(sr) else ''),
                 contact_time=df.t.iat[-1] if len(sf)+len(sr) else np.nan,final_speed=df.ve.iat[-1],
                 braked=int(df.rear_accel.min()<-.1),earliest_rear=df.loc[df.rear_accel<-.1,'t'].min())
    # Replaying the original driver's ego path is a model check, not a
    # counterfactual controller. Compare its modeled follower to the real log.
    if mode=='driver':
        gtrue=z.gR.iloc[:len(obs)].to_numpy()
        audited['rear_gap_mae']=np.nanmean(abs(gtrue-obs.gr.to_numpy()))
        audited['rear_speed_mae']=np.nanmean(abs(z.vR.iloc[:len(obs)].clip(lower=0).to_numpy()-obs.vr.to_numpy()))
    return audited,df

def configs():
    for args in product(('idm','braking'),(.2,.6,1.),(1.,1.6),(3.,6.),(False,True)):
        yield Driver(*args)

def run():
    cases=events()[0]
    results=[]
    traces=[]
    for e,q in cases.items():
        for idx,config in enumerate(configs()):
            for mode in ('driver','ttc','front','noH','pairf','recover'):
                for delay in ([.7] if mode=='driver' else [.7,1.1]):
                    summary,tr=run_case(q,config,delay,mode,0. if mode=='driver' else 6.)
                    keys=dict(event=e,config=idx,mode=mode,delay=delay)
                    results.append(dict(**keys,**asdict(config),**summary))
                    traces.append(tr.assign(**keys))
    results=pd.DataFrame(results)
    save(results,'reactive')
    pd.concat(traces).to_csv('reactive_traces.csv.gz',index=False,float_format='%.7f',
                             compression={'method':'gzip','mtime':0})
    by=results.groupby(['event','delay','mode'])
    totals=by.agg(n=('event','count'),overlap=('overlap','sum'),front=('min_front','min'),
                  rear=('min_rear','min'),braked=('braked','sum'),
                  driver_gap_mae=('rear_gap_mae','median'),driver_speed_mae=('rear_speed_mae','median'))
    print(totals.round(3).to_string())
    save(totals.reset_index(),'reactive_summary')

if __name__=='__main__':
    run()
