"""Load the public 100-Car crash minutes, without using video or personal fields."""
from pathlib import Path
from hashlib import sha256
import urllib.request
import os
import numpy as np
import pandas as pd

ORIGIN = ('https://raw.githubusercontent.com/Yiru-Jiao/Reconstruct100CarNDSData/'
          'a9db69192bbc2c9c743b7a8a2d7687671159c0e4/RawData/')
RAW = Path(os.environ.get('NDS_RAW',Path(__file__).resolve().parent/'RawData'))
FILES = {
    'HundredCar_Crash_Public_Compiled.txt': '0ac5d7974146afe091cfc06a955b4cb35c52a022d165d70b092eb43325cc1310',
    '100CarEventVideoReducedData_v1_5.txt': 'ad064ebfab1108a202bc44ecb0e905ab8faa097be128681966243d53eb753cc0',
    'EventNarratives_v1.2.pdf': '801fb64253317bc124186d9f1c80e6cf61c13051777d2300eeeebe4cf8c8c821',
    'DataDictionary_TimeSeries_v1_2.pdf': '3705992cd065d478d2bcd5e7f9e48e6c3d17734764b8294e6c994ddc80879cf4',
}

def read(name):
    file = RAW/name
    if not file.exists():
        with urllib.request.urlopen(ORIGIN+name,timeout=90) as response:
            value = response.read()
        if sha256(value).hexdigest() != FILES[name]:
            raise ValueError('Source checksum mismatch, '+name)
        RAW.mkdir(parents=True,exist_ok=True)
        file.write_bytes(value)
    if sha256(file.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError('Checksum mismatch, '+name)
    return file

def stream(d):
    """Associate each radar return at its own time using all seven target slots."""
    d = d.reset_index(drop=True)
    v = d.speed_vehicle_composite*.44704
    out = pd.DataFrame(dict(sync=d.sync,time=d.time,v=v,acc=d.longitudinal_accel*9.80665,yaw=d.yaw_rate))
    for side,z,sign in [('forward','F',1),('rearward','R',-1)]:
        ids = d.filter(regex='radar_'+side+'_ID').to_numpy()
        radius = d.filter(regex='radar_'+side+'_range_[0-9]').to_numpy()*.3048
        rr = d.filter(regex='radar_'+side+'_range_rate').to_numpy()*.3048
        az = d.filter(regex='radar_'+side+'_azimuth').to_numpy()
        lat = np.sin(az)*radius
        mask = (ids>0)&(ids<=255)&(radius>0)&(np.abs(lat)<=1.5)
        j = np.argmin(np.where(mask,radius,np.inf),axis=1)
        def val(x):
            return np.where(mask.any(1),x[np.arange(len(j)),j],np.nan)
        out[z] = val(ids)
        out['g'+z] = val(radius*np.cos(az))
        out['v'+z] = val(rr*np.cos(az))*sign+v
        out['lat'+z] = val(lat)
    return out

def events():
    """Screen by data quality only. Neither planner outputs nor interventions enter."""
    raw = pd.read_csv(read('HundredCar_Crash_Public_Compiled.txt'),low_memory=False,na_values=['.'])
    metadata = pd.read_csv(read('100CarEventVideoReducedData_v1_5.txt'),sep='\t',header=None,
                           encoding='latin1',usecols=[0,2,3,4,8,9])
    crashes = metadata[metadata[4]=='Crash']
    assert len(crashes)==68 and set(crashes[0])==set(raw.trip_id)
    selected = {}
    report = []
    for event,a,b,_,nature,kind in crashes.to_numpy():
        if nature!='Conflict with a lead vehicle' or kind!='Rear-end, striking':
            continue
        sample = stream(raw[(raw.trip_id==event)&(raw.sync>=a-20)&(raw.sync<=b)])
        d = sample[sample.sync>=a].reset_index(drop=True)
        near = d[d.gF<=.2]
        rec = dict(event=event,start=a,end=b,smallest_front=d.gF.min(),status='no_close_return')
        if len(near):
            end = int(near.sync.iat[0])
            w = d[d.sync<=end]
            rec.update(last=end,front_coverage=w.F.notna().mean(),rear_coverage=w.R.notna().mean(),
                       front_count=w.F.nunique(),rear_count=w.R.nunique(),min_speed=w.v.min())
            if (w.v<0).any() or w.v.isna().any():
                rec.update(status='missing_speed')
            elif len(w)<21 or not w.F.notna().all() or w.F.nunique()!=1:
                rec.update(status='forward_track')
            elif (w.R.nunique()!=1 or w.R.notna().mean()<.90 or w.R.iloc[[0,-1]].isna().any()
                  or w.R.isna().rolling(3).sum().max()>=3):
                rec.update(status='rear_track')
            else:
                q=sample[sample.sync<=end].copy()
                assert (np.diff(q.sync)==1).all()
                assert np.abs(np.diff(q.time)-.1).max()<.02
                assert (q.v>=0).all() and q.F.notna().all()
                q['t'] = (q.sync-a)*.1
                rec.update(status='keep',front_id=int(w.F.iat[0]),rear_id=int(w.R.iat[0]))
                selected[event]=q
        report.append(rec)
    return selected,pd.DataFrame(report)
