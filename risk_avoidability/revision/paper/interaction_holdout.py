"""Independent same-distribution margin replication. Controller stays frozen.
Primary contrast R+E vs R for min six-pair SAT gap <= .5 m (linear pose
midpoint between steps). Check actual contacts, progress, +P and a fixed
.5 m enlargement of R. No post-contact extension of a trajectory.
"""
from unittest.mock import patch
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import interaction as sim
from experiments.solver.exposure import query

def padded(state,*args,**kw):
    q=state.copy()
    q[...,7:11]+=.50
    return query(q,*args,**kw)

def run(net,cal,kind,base,pad):
    modes=['hard'] if pad else ['hard','unpaired','full']
    min_gap=np.full(len(modes)*len(base),np.inf)
    prev=None
    events=sim.contacts
    def observe(s):
        nonlocal prev
        gap=events(s)
        np.minimum(min_gap,gap.min(1),out=min_gap)
        if prev is not None:
            assert abs(prev[:,:,4]-s[:,:,4]).max()<np.pi
            np.minimum(min_gap,events(.5*(prev+s)).min(1),out=min_gap)
        prev=s.copy()
        return gap
    with patch.object(sim,'contacts',observe),patch.object(sim,'query',padded if pad else query):
        d,t=sim.simulate(net,cal,kind,base,.7,modes=modes)
    if pad:d['policy']=t['policy']='pad'
    d['min_axis_m']=min_gap
    d['near']=min_gap<=.50
    d['clear_progress']=(~d.contact)&(d.distance>=.5*5*d.speed)
    d['margin_progress']=(~d.near)&(d.distance>=.5*5*d.speed)
    return d,t.drop(columns=['run'])

def main():
    for file in ['interaction.sha256','replication.sha256']:
        for line in (sim.out/file).read_text().splitlines():
            digest,name=line.split()
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    net=sim.J.PredictorQTP(str(sim.ROOT/'full_37.pt'));net.model.to(sim.J.device)
    cal=sim.J.CF.load(str(sim.ROOT/'region.json'))
    for i,kind in enumerate(['merge','cross']):
        data=[];traces=[]
        base=sim.conditions(kind,128,713407+i)
        for k in range(0,128,64):
            for pad in (False,True):
                d,t=run(net,cal,kind,base.iloc[k:k+64],pad)
                data.append(d);traces.append(t)
                print(kind,k,pad,flush=True)
        pd.concat(data).to_csv(sim.out/f'margin_{kind}.csv.gz',index=False)
        pd.concat(traces).to_csv(sim.out/f'margin_{kind}_trace.csv.gz',index=False)
if __name__=='__main__':main()
