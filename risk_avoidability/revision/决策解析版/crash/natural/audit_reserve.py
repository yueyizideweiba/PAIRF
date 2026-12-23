"""Post hoc analysis on three recorded crashes, nine near misses and a disjoint relaxed subset."""
from pathlib import Path
import numpy as np
import pandas as pd
from reserve import Authority,DriverSensor,Stream
from check_extra import NEAR,events,screen_nears,simulate,save,stream,read

def added(seen):
    # New cases only. Keep the same 3.5 s duration, permit up to 0.2 s of
    # one-sided rear dropout and retain same IDs. Never impute future values.
    meta=pd.read_csv(read('100CarEventVideoReducedData_v1_5.txt'),sep='\t',header=None,
                     encoding='latin1',usecols=[0,2,3,4,8,9])
    raw=pd.read_csv(read(NEAR),low_memory=False,na_values=['.'])
    groups={i:x for i,x in raw.groupby('trip_id')}
    choices={}
    audit=[]
    for e,a,b,sev,nature,kind in meta.to_numpy():
        if e in seen or sev!='Near-Crash' or nature!='Conflict with a lead vehicle' or kind!='Rear-end, striking':
            continue
        if e not in groups:
            continue
        d=groups[e]
        q=stream(d[d.sync.between(a,a+35)])
        if len(q)!=36 or not (np.diff(q.sync)==1).all() or q.v.min()<0 or q.v.isna().any():
            continue
        if not q.F.notna().all() or q.F.nunique()!=1 or q.R.nunique()!=1:
            continue
        if q.R.notna().mean()<.9 or q.R.iloc[[0,-1]].isna().any() or q.R.isna().rolling(3).sum().max()>=3:
            continue
        if (q.yaw.abs()>10.).any() or q.yaw.isna().any():
            continue
        q['t']=(q.sync-a)*.1
        choices[e]=q
        audit.append(dict(event=e,peak_yaw=q.yaw.abs().max(),dropout=q.R.isna().sum()))
    save(pd.DataFrame(audit),'extra_nears')
    return choices

def run():
    crashes,_=events()
    near,_=screen_nears()
    reserve=added(near)
    print('additional',len(reserve),list(reserve))
    out=[]
    traces=[]
    proposals=[]
    for name,cases in [('crash',crashes),('near',near),('extra',reserve)]:
        for e,q in cases.items():
            for delay in [.7,1.1]:
                for mode in ['driver','pairf','gate','gate_trend','gate_noH','gate_front']:
                    state=DriverSensor()
                    policy=Authority(state,True,mode=='gate_trend') if mode.startswith('gate') else None
                    key={'gate_noH':'noH','gate_front':'front','gate':'pairf','gate_trend':'pairf'}.get(mode,mode)
                    s,d,l=simulate(Stream(q,state),key,delay=delay,policy=policy)
                    s['mode']=mode
                    s.update(event=e,group=name,hard_brake=int(s['max_brake']>=4.-1.e-6),intervened=int(np.isfinite(s['active'])))
                    bad=d[(d.t>=0)&((d.front_gap<=0)|(d.rear_gap<=0))]
                    s.update(cross=int(len(bad)>0),first=bad.t.iloc[0] if len(bad) else np.nan,
                             pair=('EF' if bad.front_gap.iloc[0]<=0 else 'ER') if len(bad) else '')
                    out.append(s)
                    traces.append(d.assign(event=e,mode=mode,delay=delay,group=name))
                    if len(l):
                        proposals.append(l.assign(event=e,mode=mode,delay=delay,group=name))
    results=pd.DataFrame(out)
    save(results,'overlay')
    save(pd.concat(traces),'overlay_trajectories')
    save(pd.concat(proposals),'overlay_actions')
    sums=results.groupby(['group','delay','mode']).agg(n=('event','count'),interventions=('intervened','sum'),
                                                        overlap=('cross','sum'),clear30=('clear30','sum'),hard=('hard_brake','sum'))
    print(sums.to_string())
    save(sums.reset_index(),'overlay_sums')

if __name__=='__main__':
    run()
