"""Attribute the acute braking contrast to a scoring change or the late emergency override.

Only compare up to the first policy difference. Calling this script never
issues vehicle commands and does not change the archived simulation.
"""
import os,gzip,json
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
results=Path(os.environ.get('REPORT',base))
source=Path(os.environ.get('OUT',base))
data=pd.read_csv(results/'records.csv').set_index(['scene','strategy'])
def read(scene,mode):
    with gzip.open(source/'reserve'/scene/(mode+'.json.gz')) as f:
        return json.load(f)['log']
def trace(z,mode,locked):
    if not z: return -1,-1,'inactive'
    score,common,new,direct,cost=map(lambda k:np.array(z[k]),['score','shared','extra','multi','cost'])
    keep=score<=max(.05,score.min()+1.e-8)
    if not locked and direct[keep].min()>.99:
        keep[6]=True
    objective={'full':common+new,'direct':direct,'noP':common}[mode]
    k=int(np.where(keep,objective+cost,np.inf).argmin())
    if not locked and z['actions'][k][0] and direct[k]>.99 and direct[6]<=direct[k]+1.e-10:
        return k,6,'lateral_guard'
    if not locked and not z['actions'][k][0] and score[k]>.45:
        return k,6,'longitudinal_guard'
    return k,k,'none'
rows=[]
for scene in sorted(set(data.index.get_level_values(0))):
    logs={m:read(scene,m) for m in ('full','direct','noP')}
    for mode in ('noP','direct'):
        locked=False
        row=dict(scene=scene,comparator=mode,extra_hard=int(data.loc[(scene,'reserveNoP' if mode=='noP' else 'reserveDirect'),'strong_brake']-data.loc[(scene,'reserve'),'strong_brake']),time=None)
        tmax=np.nanmin([7.,data.loc[(scene,'reserve'),'first'],data.loc[(scene,'reserveNoP' if mode=='noP' else 'reserveDirect'),'first']])
        for j,(x,y) in enumerate(zip(logs['full'],logs[mode])):
            if j/20>=tmax:break
            for k in ['xyz','v','pos']:assert x[k]==y[k],(scene,mode,j,k)
            if j%5: continue
            if x['info'] and y['info']:
                for k in ('cost','shared','extra','multi','score','actions'):
                    np.testing.assert_allclose(x['info'][k],y['info'][k],atol=1.e-6,rtol=1.e-6)
            a,b=[trace(v['info'],m,locked)for v,m in [(x,'full'),(y,mode)]]
            assert a[1]==x['info'].get('k',-1) and b[1]==y['info'].get('k',-1)
            if a[1]!=b[1]:
                z=x['info']
                row.update(time=j/20,full_rank=a[0],full_chosen=a[1],full_override=a[2],
                           ref_rank=b[0],ref_chosen=b[1],ref_override=b[2],
                           ref_pre_offset=z['actions'][b[0]][0],ref_pre_increment=z['extra'][b[0]],
                           full_request=z['brake'],ref_request=y['info']['brake'],
                           full_target=z['target'],ref_target=y['info']['target'])
                break
            locked=bool(x['info'].get('target',0))
        rows.append(row)
out=pd.DataFrame(rows)
extra=out.query("comparator=='noP' and extra_hard==1")
assert len(extra)==9 and (extra.ref_override=='lateral_guard').all() and (extra.ref_pre_increment>.99).all()
assert out.groupby('comparator')['time'].count().to_dict()==dict(direct=1,noP=20)
print(extra.to_string(index=False))
print(out.groupby('comparator')['time'].count())
print('Emergency override among extra acute brakes', (extra.ref_override=='lateral_guard').sum())
out.to_csv(results/'first_difference.csv',index=False)
