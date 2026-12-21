"""Warm starts and autonomous follower emergency-braking sensitivity.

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
from reactive import follow,Driver,configs
from source import events
from replay import save

def run_case(q,config,delay,mode,warm,autobrake,extra=6.):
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
    if warm:
        # Historical input to its delayed response. Use each vehicle's own
        # pre-event measurements. Missing rear detections are not backfilled.
        for old in q[q.t<0].itertuples():
            if not np.isfinite(old.gR):
                continue
            memory.append((max(0.,old.vR),old.gR,old.v,old.gF,max(0.,old.vF)))
    first_aeb=np.nan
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
        if autobrake:
            # The follower observes its own immediate leader and stores a
            # reserve for a 0.2 s sensor + actuator lag. Same branch for every
            # ego method. No follower is given plans or requests.
            stopping=vr*(.2+.5*config.maximum/10.)+vr*vr/(2*config.maximum)
            if stopping>r-.3+v*v/12.:
                ar_target=-config.maximum
                if np.isnan(first_aeb):
                    first_aeb=t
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
    audited.update(aeb_time=first_aeb,aeb=int(np.isfinite(first_aeb)))
    return audited,df


def run():
    cases=events()[0]
    results=[]
    for e,q in cases.items():
        for idx,config in enumerate(configs()):
            for mode in ('driver','pairf','recover'):
                for delay in ([.7] if mode=='driver' else [.7,1.1]):
                    for warm,backup in product((False,True),repeat=2):
                        s,tr=run_case(q,config,delay,mode,warm,backup,0. if mode=='driver' else 6.)
                        results.append(dict(event=e,config=idx,mode=mode,delay=delay,warm=warm,
                                            backup=backup,**asdict(config),**s))
    results=pd.DataFrame(results)
    save(results,'response')
    by=results.groupby(['warm','backup','delay','mode'])
    totals=by.agg(n=('event','count'),overlap=('overlap','sum'),front=('min_front','min'),
                  rear=('min_rear','min'),braked=('braked','sum'),aeb=('aeb','sum'),
                  driver_gap_mae=('rear_gap_mae','median'),driver_speed_mae=('rear_speed_mae','median'))
    print(totals.round(3).to_string())
    save(totals.reset_index(),'response_summary')

if __name__=='__main__':
    run()
