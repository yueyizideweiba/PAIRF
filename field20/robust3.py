"""Matched conditions. Change controller delay or retrain only, without refitting thresholds."""
import loop as l, conditional as co, updated as u
from road_fit import run
from metrics3 import paired
import pandas as pd, torch
from pathlib import Path
def execute():
    rows=[];co.activate()
    for seed in [37,67,97]:
        if seed!=37:
            path=l.out/f'map{seed}.pt'
            if not path.exists():run(True,seed=seed)
            net=u.get_net('map')
            with torch.inference_mode():net.load_state_dict(torch.load(path,weights_only=True,map_location=u.dev))
        for delay in ([10,28] if seed==37 else [18]):
            l.root=l.out/f'robust{seed}'
            l.root.mkdir(exist_ok=True)
            policies=['pair','brake','nopair','legacy']
            for group in (90451,90217):
                l.run(group,512,delay,policies)
            def get(q):return pd.concat([pd.read_csv(l.root/f'{g}_512_{delay}_{k}_{q}.csv') for g in (90451,90217) for k in ('merge','cross')],ignore_index=True)
            ref=get('pair')
            for p in policies:
                a=get(p)
                assert a[['case','kind']].equals(ref[['case','kind']])
                rows.append([seed,delay,p,a.hit.sum(),a.ego.sum(),a.success.sum(),*paired(a.hit,ref.hit)])
            t=pd.DataFrame(rows,columns='net ticks policy hit ego success gains losses p'.split())
            print(t.to_string(index=False),flush=True)
            t.to_csv(l.out/'robust3.csv',index=False)
if __name__=='__main__':execute()
