"""Recover a radar-only record for a distinct crash role, using the 100-Car files."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault('NDS_RAW', str(Path.home()/'.cache'/'pairfield'/'vtti-100-car'))
from source import read, stream


def extract():
    raw = pd.read_csv(read('HundredCar_Crash_Public_Compiled.txt'), low_memory=False, na_values=['.'])
    meta = pd.read_csv(read('100CarEventVideoReducedData_v1_5.txt'), sep='\t', header=None,
                       encoding='latin1', usecols=[0, 2, 3, 4, 8, 9])
    crashes = meta[meta[4]=='Crash']
    assert len(crashes) == 68 and set(crashes[0]) == set(raw.trip_id)
    rear = crashes[(crashes[8]=='Conflict with a following vehicle') & (crashes[9]=='Rear-end, struck')]
    screens, selected = [], []
    for event, start, end, *_ in rear.to_numpy():
        d = stream(raw[(raw.trip_id == event) & raw.sync.between(start, end)])
        rec = dict(event=event, start=start, end=end, closest_rear=d.gR.min(),
                   closest_front=d.gF.min(), status='no_close_rear')
        screens.append(rec)
        near = d[d.gR <= .2]
        if near.empty:
            continue
        # Look back at most 3 seconds. Only the offline screen knows the endpoint.
        stop = near.sync.iat[0]
        q = d[d.sync.between(stop-30, stop)].copy()
        rec.update(first=q.sync.iat[0], last=stop, ticks=len(q), front_ids=q.F.nunique(),
                   rear_ids=q.R.nunique(), front_missing=q.F.isna().sum(), rear_missing=q.R.isna().sum())
        if len(q)<21 or not (np.diff(q.sync)==1).all() or np.abs(np.diff(q.time)-.1).max() >= .02:
            rec.update(status='window')
        elif not (q.v>=0).all() or q.acc.isna().any():
            rec.update(status='ego_data')
        elif not q.R.notna().all() or q.R.nunique()!=1:
            rec.update(status='rear_track')
        elif q.F.nunique()!=1 or q.F.isna().sum()>1 or q.F.iloc[[0,-1]].isna().any():
            rec.update(status='front_track')
        else:
            rec.update(status='keep', front_id=int(q.F.iat[0]), rear_id=int(q.R.iat[0]))
            q['event']=event
            selected.append(q)
    assert len(rear)==12 and [r['event'] for r in screens if r['status']=='keep']==[8941]
    return pd.DataFrame(screens), pd.concat(selected,ignore_index=True)


if __name__ == '__main__':
    sc,obs=extract()
    sc.to_csv(HERE/'screen.csv',index=False,float_format='%.12f')
    obs.to_csv(HERE/'radar.csv',index=False,float_format='%.12f')
    print(sc[['event','closest_rear','status']].to_string(index=False))
