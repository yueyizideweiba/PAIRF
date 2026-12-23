"""Sensitivity to the window end and initial actuator acceleration.

This audit uses its own rollout of the frozen controllers. It verifies the
unmodified case before comparing an earlier cutoff and a nonzero acceleration
at the instant the first automatic braking request becomes effective.
"""
from itertools import product
from collections import deque
import numpy as np
import pandas as pd
from brake import Observation, REPLAN, DT, step, select
from reserve import DriverSensor
from recovery import Recover
from reactive import configs, follow
from replay import save
from source import events


def trial(q, driver, delay, backup, controller, carry):
    """At onset only, take the rear state from radar. Then integrate the rear at 50 Hz."""
    before=q[q.t<0]
    rows=list(q[q.t>=0].itertuples())
    sensor=DriverSensor()
    if controller=='deficit':
        from deficit import Deficit
        pick=Deficit(sensor)
    elif controller=='trend_guard':
        from trend_guard import TrendGuard
        pick=TrendGuard(sensor)
    else:
        pick=select if controller=='pairf' else Recover(sensor)
    history=deque(maxlen=round(driver.lag*10)+1)
    for r in before.itertuples():
        if np.isfinite(r.gR):
            history.append((max(0.,r.vR),r.gR,r.v,r.gF,max(0.,r.vF)))
    queue=deque([None]*round(delay/DT))
    h=round(.1/DT)
    assert np.isclose(h*DT,.1) and REPLAN%h==0
    baseline=x=a=ar=0.
    r=rows[0]
    xr=-r.gR
    vr=max(0.,r.vR)
    previous=r.v
    sent=active=False
    first_acc=np.nan
    front=rear=np.inf
    for i in range(len(rows)+60):
        if i<len(rows):
            r=rows[i]
            if i:
                baseline+=.05*(previous+r.v)
            previous=r.v
            xf=baseline+r.gF
            vf=max(0.,r.vF)
            if not active:
                x,v=baseline,r.v
                sensor.acc=r.acc
                if carry:
                    a=r.acc
        else:
            vf=0.
            if not active:
                x+=v*.1
                a=sensor.acc=0.
        gf,gr=xf-x,x-xr
        front=min(front,gf)
        rear=min(rear,gr)
        if gf<=0 or gr<=0:
            break
        if i*h%REPLAN==0:
            seen=Observation(v,vf,vr,gf,gr,a,tuple(z if z is not None else 0. for z in queue))
            b=pick(seen,'pairf')[0]
            sent=sent or b>0.
        history.append((vr,gr,v,gf,vf))
        target=follow(history[0],driver)
        if backup and vr*(.2+driver.maximum/20.)+vr**2/(2*driver.maximum)>gr-.3+v**2/12.:
            target=-driver.maximum
        for _ in range(h):
            packet=queue.popleft()
            queue.append(-b if sent else None)
            if packet is not None:
                if not active:
                    first_acc=a
                active=True
                dx,v,a=step(v,a,packet)
                x+=dx
            ar+=max(-10*DT,min(10*DT,target-ar))
            vn=max(0.,vr+ar*DT)
            xr+=.5*(vn+vr)*DT
            vr=vn
    return dict(n=i+1,first_acc=first_acc,min_front=front,min_rear=rear,
                front=int(front<=0),rear=int(rear<=0),overlap=int(min(front,rear)<=0))


def main():
    reference=pd.read_csv('response.csv').query('warm').set_index(['event','config','delay','mode','backup'])
    cases=events()[0]
    audit=[]
    for e,q in cases.items():
        # Data quality audit only. No pulse or event flag enters the controller.
        pulse=q[(q.t>=0)&(q.acc<=-3.)].iloc[0]
        assert q[q.t>=0].acc.notna().all()
        prefix=q[q.sync<pulse.sync]
        for early,carry in product((False,True),repeat=2):
            tag=prefix if early else q
            for idx,cfg in enumerate(configs()):
                for delay,mode,backup in product((.7,1.1),('pairf','recover'),(False,True)):
                    s=trial(tag,cfg,delay,backup,mode,carry)
                    if not (early or carry):
                        r=reference.loc[(e,idx,delay,mode,backup)]
                        for x in ['n','min_front','min_rear','overlap']:
                            assert np.isclose(s[x],r[x],rtol=0.,atol=1.e-6),(e,idx,x,s[x],r[x])
                    audit.append(dict(event=e,config=idx,early=early,carry=carry,end=tag.t.iat[-1],
                                      delay=delay,mode=mode,backup=backup,**s))
    result=pd.DataFrame(audit)
    save(result,'truncation')
    by=result.groupby(['early','carry','delay','mode','backup'])
    totals=by.agg(n=('event','count'),overlap=('overlap','sum'),front=('front','sum'),rear=('rear','sum'),
                  min_front=('min_front','min'),min_rear=('min_rear','min'))
    print(totals.round(3).to_string())
    save(totals.reset_index(),'truncation_summary')


if __name__=='__main__':
    main()
