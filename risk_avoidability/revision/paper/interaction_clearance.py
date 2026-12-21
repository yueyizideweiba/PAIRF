"""Resimulate saved action sequences, without prediction, for margin sensitivity.
Measure near contacts over the full active trajectory (including t=0).
No counterfactual simulation after terminal contact is used.
"""
from unittest.mock import patch
import numpy as np
import pandas as pd
import interaction as sim
from interaction_stats import out,read,names
from interaction_stress import crowded

def check(split,kind,base,delay):
    d,t=read(split,kind)
    d=d.set_index(['policy','case'])
    t["t"]=t.t.round(3)
    t=t[t.act.notna()].set_index(['policy','case','t']).sort_index()
    keys=pd.MultiIndex.from_product([names,base.case],names=['policy','case'])
    h=d.loc[keys]
    n=len(h)
    tick=0
    def cached(net,cal,obs,accel,queue,case,policy):
        nonlocal tick
        now=round(.2*tick,3)
        active=h.stop>now+1.e-8
        rows=t.xs(now,level='t').loc[keys[active]]
        assert (rows.index.get_level_values('policy')==policy).all()
        np.testing.assert_allclose(obs[:,-1].reshape(len(obs),20),rows.iloc[:,:20].values,atol=1.e-7)
        tick+=1
        return rows.act.values,rows.ref.values,np.full((len(obs),4),np.nan)
    minimum=np.full(n,np.inf)
    events=sim.contacts
    prev=None
    def observe(states):
        nonlocal prev,minimum
        gap=events(states)
        minimum=np.minimum(minimum,gap.min(1))
        if prev is not None:
            # Midpoint sensitivity uses linearly interpolated poses, not a
            # change to controller timing, dynamics or the stop condition.
            mid=(prev+states)*.5
            assert abs(prev[:,:,4]-states[:,:,4]).max()<np.pi
            minimum=np.minimum(minimum,events(mid).min(1))
        prev=states.copy()
        return gap
    with patch.object(sim,'contacts',observe),patch.object(sim,'choose_actions',cached):
        again,_=sim.simulate(None,None,kind,base,delay)
    for col in ['contact','stop','distance','changed','calls']:
        np.testing.assert_allclose(h[col],again[col],atol=1.e-7)
    assert (minimum[h.contact]<=0).all()
    result=h[['contact']].copy()
    result['min_axis_m']=minimum
    for mm in (0,100,250,500,1000):
        result[f'le{mm}']=minimum<=mm/1000
    return result.reset_index().assign(kind=kind,split=split)

if __name__=='__main__':
    data=[]
    for split,n,seed,delay in [('test',192,93401,.7),('lag',96,33257,1.1),('stress',96,None,.7)]:
        for i,kind in enumerate(['merge','cross']):
            p=crowded(kind) if split=='stress' else sim.conditions(kind,n,seed+i)
            data.append(check(split,kind,p,delay))
    q=pd.concat(data)
    print(q.groupby(['split','policy'])[['contact','le0','le100','le250','le500','le1000']].sum())
    q.to_csv(out/'interaction_clearance.csv.gz',index=False)
