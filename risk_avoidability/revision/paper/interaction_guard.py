"""Additional fixed-braking controls. Keep the frozen simulator, only replace
the action selector, without loading the predictor or changing the main study.
"""
from unittest.mock import patch
import interaction as sim
import numpy as np
import pandas as pd
from interaction_stress import crowded

def decide(net,cal,obs,accel,queue,kind,policy):
    # Call the unchanged gap-only branch. Record the two margins it computes
    # to ensure identical actor selection, delayed commands and fallback.
    with patch.object(sim,'margins',side_effect=sim.margins) as wrapper:
        act,ref,audit=sim.choose_gap(net,cal,obs,accel,queue,kind,np.full(len(obs),'gap'))
        front,back=wrapper.side_effect(*wrapper.call_args.args)
    valid=np.minimum(front,back)>=1.
    demand=np.select([policy=='light',policy=='strong'],[1,3],default=0)
    nearest=np.where(valid,np.abs(np.arange(4)-demand[:,None]),10).argmin(1)
    return np.where(valid.any(1),nearest,ref),ref,audit

def main():
    records=[]
    for split,n,seed,delay in [('test',192,93401,.7),('lag',96,33257,1.1),('stress',96,None,.7)]:
        for i,kind in enumerate(['merge','cross']):
            p=crowded(kind) if split=='stress' else sim.conditions(kind,n,seed+i)
            with patch.object(sim,'choose_gap',sim.choose_actions,create=True),patch.object(sim,'choose_actions',decide):
                d,_=sim.simulate(None,None,kind,p,delay,modes=['gap','light','strong'])
            old=pd.read_csv(sim.out/f'interaction_{split}_{kind}.csv.gz')
            base=old.query('policy=="gap"').reset_index(drop=True)
            pd.testing.assert_frame_equal(d.iloc[:n],base,check_dtype=False,atol=1.e-8)
            records.append(d.iloc[n:].assign(split=split))
    extra=pd.concat(records,ignore_index=True)
    extra.to_csv(sim.out/'interaction_guard.csv.gz',index=False)
    print(extra.groupby(['split','policy','kind'])[['front','rear','other','contact','braked']].sum())
    for split in ('test','lag','stress'):
        old=pd.concat([pd.read_csv(sim.out/f'interaction_{split}_{kind}.csv.gz') for kind in ['merge','cross']])
        full=old.query('policy=="full"').set_index(['kind','case'])
        for policy in ('light','strong'):
            q=extra[(extra.split==split)&(extra.policy==policy)].set_index(['kind','case']).loc[full.index]
            clear=~(q.contact|full.contact)
            print(split,policy,'count saved added both clear full dist vs ref',q.contact.sum(),
                  (q.contact&~full.contact).sum(),(~q.contact&full.contact).sum(),clear.sum(),
                  full.distance[clear].mean(),q.distance[clear].mean())
if __name__=='__main__': main()
