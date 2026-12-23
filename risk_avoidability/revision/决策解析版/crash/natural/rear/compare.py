"""Replay a separately screened rear-end role. No thresholds or controllers are fitted here."""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from deficit import Deficit
from recovery import Recover
from replay import simulate
from reserve import DriverSensor,Stream
from reactive import configs
from truncation import trial


def prepare(raw):
    q=raw.copy().reset_index(drop=True)
    q['t']=.1*(q.sync-q.sync.iloc[0])
    q['front_propagated']=q.F.isna().astype(int)
    for i in np.where(q.F.isna())[0]:
        prev=q.iloc[i-1]
        # Move the previous target in absolute coordinates using only past target speed.
        q.loc[i,'gF']=prev.gF+.1*max(0.,prev.vF)-.05*(prev.v+q.loc[i,'v'])
        q.loc[i,'vF']=max(0.,prev.vF)
    assert q[['gF','vF','gR','vR','v','acc']].notna().all().all()
    return q


def run(q,mode,delay,dfront=0.,drear=0.):
    z=q.copy()
    z['gF']+=dfront
    z['gR']+=drear
    sensor=DriverSensor()
    controller={'recover':Recover,'deficit':Deficit}.get(mode)
    if controller is not None:
        s,d,_=simulate(Stream(z,sensor), mode='pairf',delay=delay,policy=controller(sensor))
    else:
        s,d,_=simulate(z, mode=mode,delay=delay)
    # Evaluate until first overlap. No continuation of an overlapping trajectory is scored.
    hit=d[(d.front_gap<=0.)|(d.rear_gap<=0.)]
    if len(hit):
        d=d.iloc[:int(hit.index[0])+1].copy()
    summary=dict(mode=mode,delay=delay,dfront=dfront,drear=drear,sent=s['sent'],active=s['active'],
                 n=len(d),min_front=d.front_gap.min(),min_rear=d.rear_gap.min(),
                 end_speed=d.v.iat[-1],front=int(d.front_gap.min()<=0.),rear=int(d.rear_gap.min()<=0.))
    return summary,d


def main():
    q=prepare(pd.read_csv(HERE/'radar.csv'))
    pulse=q[q.acc>=3.].iloc[0]
    assert int(pulse.sync)==14425 and int(q.sync.iloc[-1])==14431
    cases=dict(before_pulse=q[q.sync<pulse.sync],near_return=q)
    modes=('driver','ttc','front','noH','pairf','recover','deficit')
    results,logs=[],[]
    for stop,chunk in cases.items():
        for mode,delay,df,dr in product(modes,(.7,1.1),(-.3,0.,.3),(-.3,0.,.3)):
            s,d=run(chunk,mode,delay,df,dr)
            results.append(dict(stop=stop,**s))
            if df==0. and dr==0.:
                logs.append(d.assign(stop=stop,mode=mode,delay=delay))
                # The two cutoffs must induce identical commands up to the common endpoint.
                if stop=='near_return':
                    old=run(cases['before_pulse'],mode,delay)[1]
                    pd.testing.assert_frame_equal(d.iloc[:len(old)],old,check_exact=True)
    archive=pd.DataFrame(results)
    archive.to_csv(HERE/'bias.csv',float_format='%.9f',index=False)
    main=archive.query('dfront==0 and drear==0')
    main.to_csv(HERE/'fixed.csv',float_format='%.9f',index=False)
    pd.concat(logs,ignore_index=True).to_csv(HERE/'traces.csv',float_format='%.9f',index=False)
    print(main[['stop','mode','delay','sent','active','min_front','min_rear','end_speed']].round(3).to_string(index=False))
    # Only the pulse-free prefix is used to seed independent-follower runs.
    # Reuse the previous trial implementation including its acceleration and brake conventions.
    built=[]
    chunk=cases['before_pulse']
    for i,driver in enumerate(configs()):
        for carry,backup,mode,delay in product((False,True),(False,True),('pairf','recover','deficit'),(.7,1.1)):
            result=trial(chunk,driver,delay,backup,mode,carry)
            built.append(dict(config=i,**vars(driver),carry=carry,backup=backup,mode=mode,delay=delay,**result))
    trials=pd.DataFrame(built)
    trials.to_csv(HERE/'responsive.csv',float_format='%.9f',index=False)
    totals=trials.groupby(['delay','backup','carry','mode']).agg(
        n=('config','size'),front=('front','sum'),rear=('rear','sum'),overlap=('overlap','sum'),
        min_front=('min_front','min'),min_rear=('min_rear','min'))
    totals.to_csv(HERE/'totals.csv', float_format='%.9f')
    print(totals.round(3).to_string())
    assert len(trials)==1152 and len(archive)==252
    # The responsive environment can only receive the rear vehicle's initial state.
    modified=chunk.copy()
    modified.loc[modified.t>0,['gR','vR']]=np.nan
    for i,driver in enumerate(configs()):
        reference=trials.query('config==@i and delay==1.1 and mode=="pairf" and carry and backup').iloc[0]
        b=trial(modified,driver,1.1,True,'pairf',True)
        for k,v in b.items():
            assert np.isclose(v,reference[k],equal_nan=True)
    print('Common prefixes and rear-state masking checks passed.')


if __name__=='__main__':
    main()
