"""Numerical, provenance, prefix invariance and rendering checks."""
from pathlib import Path
import json
import subprocess
import numpy as np
import pandas as pd
from PIL import Image
from source import events,FILES,read
from replay import simulate
from reserve import Stream,DriverSensor
from recovery import Recover
from reactive import run_case,configs
from brake import Observation,predict,step,DT,ACTIONS
from solver.pairf import distance

def csv(name):
    return pd.read_csv(name+'.csv')

def main():
    for name in ('freeze','extra','reserve','continuation','recovery','reactive','response'):
        subprocess.run(['sha256sum','-c','--quiet',name+'.sha256'],check=True)
    for name in FILES:
        read(name)
    cases,report=events()
    assert len(report)==14 and list(cases)==[8469,8657,8676]
    print('raw metadata, unit conversion and target continuity PASS')
    summary=csv('summary')
    for event,q in cases.items():
        z=summary[summary.event==event]
        for k in ('driver','pairf','front','ttc','coast','noH'):
            s,d,_=simulate(q,k)
            traced=z[z['mode']==k].iloc[0]
            for field in ('min_front','min_rear','end_speed','sent','active','clear30'):
                assert np.isclose(traced[field],s[field],atol=1.e-6,equal_nan=True)
            if k=='driver':
                assert np.allclose(d.x,d.baseline_x)
            assert np.allclose(d.x+d.front_gap,d.xf)
            assert np.allclose(d.x-d.rear_gap,d.xr)
            if k=='pairf':
                assert abs(s['active']-s['sent']-.7)<1.e-6
                assert np.allclose(d.x[d.t<=s['active']],d.baseline_x[d.t<=s['active']])
        for k in ('pairf','recover'):
            for cutoff in (0.,.5,1.2,1.7,2.):
                runs=[]
                for change in (False,True):
                    df=q.copy()
                    if change:
                        future=df.t>cutoff+.0001
                        df.loc[future,['gF','gR','v','vF','vR','acc']]=[7.,1.,3.,2.,4.,2.]
                    state=DriverSensor()
                    _,d,_=simulate(Stream(df,state),policy=Recover(state) if k=='recover' else None)
                    runs.append(d[d.t<=cutoff+.0001])
                pd.testing.assert_frame_equal(*runs)
        cfg=next(configs())
        result=run_case(q,cfg,.7,'pairf')[1]
        altered=q.copy()
        altered.loc[altered.t>.001,['gR','vR']]=[20.,30.]
        other=run_case(altered,cfg,.7,'pairf')[1]
        pd.testing.assert_frame_equal(result,other)
    print('recorded inputs, prefix invariance, rear-log isolation PASS')
    rng=np.random.default_rng(204)
    for i in range(10):
        state=Observation(*rng.uniform(.1,8.,size=5),-rng.uniform(0.,3.),
                          tuple(-rng.choice(ACTIONS,size=35)))
        f,r=predict(state)
        for j,b in enumerate(ACTIONS):
            x,v,a=0.,state.v,state.accel
            ds=[]
            for cmd in list(state.pending)+[-b]*115:
                dx,v,a=step(v,a,cmd)
                x+=dx
                ds.append(x)
            t=np.arange(1,151)*DT
            assert np.isclose(min(state.gf+state.front_v*t-ds),f[j,0])
            assert np.isclose(min(ds+state.gr-state.rear_v*t),r[j,2])
    print('queued dynamics match scalar integration PASS')
    a=csv('reactive')
    b=csv('response')
    b=b[(~b.warm)&(~b.backup)]
    keys=['event','config','mode','delay']
    a=a[a['mode'].isin(b['mode'].unique())].sort_values(keys).reset_index(drop=True)
    b=b.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b[a.columns],check_dtype=False)
    print('reactive pilot replication PASS')
    for event in cases:
        movie=Path('event%d.mp4'%event)
        data=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(movie)]))
        stream=data['streams'][0]
        assert stream['width']==1440 and stream['height']==836
        n=len(cases[event])
        assert int(stream['nb_frames'])==2*n-1+40
        image=Image.open(movie.with_suffix('.gif'))
        assert image.n_frames>=n-1 and image.size==(1080,627)
        image.seek(image.n_frames-1)
        print(movie,'validated',stream['nb_frames'],'video frames,',image.n_frames,'GIF frames')
    print('checks complete')

if __name__=='__main__':
    main()
