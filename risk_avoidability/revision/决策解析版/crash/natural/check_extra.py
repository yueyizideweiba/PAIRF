"""Secondary, fixed-horizon evaluation on 100-Car near crashes with two valid tracks."""
from pathlib import Path
import numpy as np
import pandas as pd
from source import FILES,read,stream,events
from replay import simulate,save
from trend import DelayTrend

NEAR='HundredCar_NearCrash_Public_Compiled.txt'
FILES[NEAR]='64d12c2ef4e2bb463f2de4ffc43a573100430a852b5fa53537790b905511dab4'

def screen_nears():
    # Common 3.5-second window, continuous same-ID returns on both sides,
    # valid ego speed, at most 5 degrees/second yaw-rate magnitude.
    meta=pd.read_csv(read('100CarEventVideoReducedData_v1_5.txt'),sep='\t',header=None,
                     encoding='latin1',usecols=[0,2,3,4,8,9])
    meta=meta[meta[4]=='Near-Crash']
    raw=pd.read_csv(read(NEAR),low_memory=False,na_values=['.'])
    data={i:d for i,d in raw.groupby('trip_id')}
    report=[]
    trials={}
    print('Near crashes in annotations, records',len(meta),len(data))
    for event,a,b,_,nature,kind in meta.to_numpy():
        if nature!='Conflict with a lead vehicle' or kind!='Rear-end, striking':
            continue
        rec=dict(event=event,start=a,end=b)
        report.append(rec)
        if event not in data:
            rec.update(status='no_record')
            continue
        d=data[event]
        q=stream(d[d.sync.between(a,a+35)])
        if len(q)!=36 or not (np.diff(q.sync)==1).all():
            rec.update(status='missing_ticks')
        elif (q.v<0).any() or q.v.isna().any():
            rec.update(status='missing_speed')
        elif (q.yaw.abs()>5.).any() or q.yaw.isna().any():
            rec.update(status='yaw')
        elif not q.F.notna().all() or q.F.nunique()!=1:
            rec.update(status='front')
        elif not q.R.notna().all() or q.R.nunique()!=1:
            rec.update(status='rear')
        else:
            rec.update(status='keep')
            q['t']=(q.sync-a)*.1
            trials[event]=q
    return trials,pd.DataFrame(report)

def run(cases,name):
    results=[]
    traces=[]
    for e,q in cases.items():
        for delay in (.7,1.1):
            for mode in ('driver','ttc','front','noH','pairf','trend'):
                s,d,l=simulate(q,mode=mode if mode!='trend' else 'pairf',delay=delay,
                               policy=DelayTrend() if mode=='trend' else None)
                s['mode']=mode
                s['hit_front']=int(s['min_front']<=0)
                s['hit_rear']=int(s['min_rear']<=0)
                s['any_hit']=max(s['hit_front'],s['hit_rear'])
                s['unclear']=1-s['clear30']
                s['did_intervene']=int(np.isfinite(s['active']))
                s['hard_brake']=int(s['max_brake']>=4.-1.e-6)
                results.append(dict(event=e,**s))
                if mode=='trend':
                    traces.append(d.assign(event=e,delay=delay,mode=mode))
    if not results:
        print('No valid windows')
        return
    save(pd.concat(traces),name+'_trend')
    out=pd.DataFrame(results)
    save(out,name+'_paired')
    sums=out.groupby(['delay','mode'])[['event','any_hit','hit_front','hit_rear','unclear','did_intervene','hard_brake']].agg(
        {k:('count' if k=='event' else 'sum') for k in ['event','any_hit','hit_front','hit_rear','unclear','did_intervene','hard_brake']})
    print(sums.to_string())
    save(sums.reset_index(),name+'_sums')

if __name__=='__main__':
    run(events()[0],'crash')
    near,report=screen_nears()
    print(report.status.value_counts().to_string())
    save(report,'near_screen')
    run(near,'near')
