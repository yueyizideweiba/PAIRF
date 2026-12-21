"""Recount decision deltas conditional on changes. No data from these checks enters selection."""
import json, gzip
from pathlib import Path
import pandas as pd,numpy as np
V=Path(__file__).parent
N=V/'study/nine'
def compare():
    files=sorted((N/'shadow').glob('*.csv.gz'))
    rows=[]
    for p in files:
        a=pd.read_csv(p)
        split,k,seed,n,m=p.name.split('_')
        group=split+'_'+k if k in ('occluded','aware') else split
        s=a.loc[a['switch']>0].copy()
        s['group']=group;s['scenario_type']=k;s['seed']=int(seed)
        s['P_reduction']=s.P_ablate-s.P_full
        s['B_benefit_lost']=s.B_drop_ablate-s.B_drop_full
        rows.append(s)
    d=pd.concat(rows,ignore_index=True)
    d.to_csv(V/'study/changed13.csv',index=False)
    summary=d.groupby('group').agg(n=('case','size'),P_before=('P_ablate','mean'),P_after=('P_full','mean'),reduced=('P_reduction',lambda x:(x>1.e-10).sum()),B_gain_before=('B_drop_ablate','mean'),B_gain_after=('B_drop_full','mean'),less_relief=('B_benefit_lost',lambda x:(x>1.e-10).sum()))
    summary.to_csv(V/'study/effect13.csv')
    r=summary.loc['primary']
    assert r.n==r.reduced==22 and r.less_relief==19
    assert r[['P_before','P_after','B_gain_before','B_gain_after']].round(4).tolist()==[.0452,.0005,.0522,.0166]
    # Geometry of the designated pair over all 51 recorded timestamps. Not a trial inclusion criterion.
    a=pd.read_csv(N/'check_conflict.csv')
    ids=a[(a.covered==51)&(a.measured_min<=1.5)].j
    with gzip.open(N/'trials.jsonl.gz','rt') as stream:t=pd.DataFrame(json.loads(r) for r in stream)
    x=t[t.j.isin(ids)]
    assert len(ids)==51 and len(x)==51*26 and x.hit.notna().all()
    public=x.groupby(['bg','method'])[['hit','road','goal','steps']].sum().astype(int)
    public.to_csv(V/'study/close51.csv')
    assert [public.loc[(bg,k),['hit','goal']].to_list() for bg in ['idm','ppo'] for k in ['hybrid','protect']]==[[1,45],[0,44],[1,49],[0,46]]
    for bg in ['idm','ppo']:
        for method in ['solo','mean']:
            for col in ['hit','road','goal']:
                assert public.loc[(bg,method),col]==public.loc[(bg,'protect'),col]
    return dict(public_close_pairs=len(ids),same_state_changes=int(r.n),less_background_relief=int(r.less_relief))
if __name__=='__main__':print(compare())

