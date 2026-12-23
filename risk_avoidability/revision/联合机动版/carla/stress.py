"""Cross-check actors and steering at the exact frame where policies split."""
import gzip,json
import numpy as np
import pandas as pd
from pathlib import Path
def load(p):return json.load(gzip.open(str(p)))
def rows(stage):
    data=[]
    for case in sorted(Path(stage).iterdir()):
        if not case.is_dir():continue
        files=list(case.glob('*.json.gz'))
        root=load(case/'full.json.gz')
        n=len(root['log']);st0=np.array([t['xyz'] for t in root['log']])
        for p in sorted(files):
            z=load(p)
            ps=np.array([a['xyz'] for a in z['log']])
            assert np.array_equal(ps[0],st0[0])
            k=next((j for j,(a,b) in enumerate(zip(root['log'],z['log'])) if a['cmd'][0]!=b['cmd'][0] or a['steer'][0]!=b['steer'][0]),None)
            u=np.max(abs(ps[:,1:]-st0[:,1:]),axis=(1,2))
            g=np.flatnonzero(u>1e-5)
            if len(g):assert k is not None and k<g[0]
            data.append(dict(stage=stage,scene=case.name,mode=z['mode'],command_diff_s=None if k is None else k/20.,
                    background_diff_s=g[0]/20. if len(g) else None,states_equal=int(np.array_equal(ps,st0)),
                    first=round((z['collisions'][0][0]-z['log'][0]['frame'])/20.,2) if z['collisions'] else None,
                    initial=np.max(abs(st0[0]-ps[0])),time_brake=sum(t['cause'][0]=='brake' for t in z['log'])/20.))
    return data
if __name__=='__main__':
    groups=['examples','study','revisit','confirm','diagnostic','after','previous','mixed']
    df=pd.DataFrame([z for stage in groups for z in rows(stage)])
    print(df.groupby(['stage','mode']).states_equal.sum())
    df.to_csv('same_initial.csv',index=False)
