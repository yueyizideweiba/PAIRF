"""Per-episode paired analysis. A policy stops on first contact of ANY pair."""
from pathlib import Path
from scipy.stats import binomtest
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent/'study'
names=['gap','cvhard','cvfield','hard','soft','unpaired','full']

def read(split,kind):
    d=pd.read_csv(out/f'interaction_{split}_{kind}.csv.gz')
    a=pd.read_csv(out/f'interaction_{split}_{kind}_trace.csv.gz')
    keys=['policy','case']
    assert d.policy.nunique()==7 and d.groupby('case').size().eq(7).all()
    assert not d.duplicated(keys).any() and not a.duplicated(keys+['t']).any()
    assert ((d.front|d.rear|d.other)==d.ego).all() and (d.contact==(d.ego|d.background)).all()
    assert (d.groupby('case')[list(d.columns[1:d.columns.get_loc('policy')])].nunique()==1).all().all()
    # The final pose is sampled at the terminating simulator step, not the 5 Hz controller step.
    z=d.set_index(keys).sort_index()
    last=a.groupby(keys).tail(1).set_index(keys).sort_index()
    np.testing.assert_allclose(z.stop,last.t);np.testing.assert_allclose(z.distance,last.x0)
    used=a[a.act.notna()].copy()
    assert used[used.policy=='gap'].act.eq(used[used.policy=='gap'].ref).all()
    np.testing.assert_array_equal(used.assign(changed=used.act!=used.ref).groupby(keys).changed.sum(),z.changed)
    init=a.query('t==0').groupby('case')[[f'{s}{i}' for i in range(4) for s in ['x','z','vx','vz','yaw']]]
    assert (init.nunique()==1).all().all()
    return d,a

def summary():
    counts=[];pairs=[]
    rng=np.random.default_rng(4971)
    for split in ['pilot','test','lag','stress']:
        data=[]
        for kind in ['merge','cross']:
            d,a=read(split,kind)
            data.append(d)
        for kind,d in zip(['merge','cross','both'],[*data,pd.concat(data)]):
            def pivot(name):return d.pivot(index=['kind','case'],columns='policy',values=name)
            contact=pivot('contact')
            n=len(contact)
            z=d.groupby('policy')[['ego','rear','front','other','background','contact','changed','calls','braked']].sum().loc[names]
            z['n']=n;z['split']=split;z['type']=kind
            counts.append(z.reset_index())
            # For the aggregate resample within each family.
            idx=np.hstack([rng.choice(np.flatnonzero(contact.index.get_level_values(0)==v),(5000,(contact.index.get_level_values(0)==v).sum()))
                            for v in contact.index.get_level_values(0).unique()])
            for ref in names[:-1]:
                saved=contact[ref]&~contact.full
                added=contact.full&~contact[ref]
                diff=added.astype(float)-saved.astype(float)
                ci=np.percentile(diff.values[idx].mean(1)*100,[2.5,97.5])
                common=~(contact.full|contact[ref])
                def both(metric):
                    q=pivot(metric)[common]
                    return [q.full.mean(),q[ref].mean()]
                m=saved.sum()+added.sum()
                p=binomtest(added.sum(),m).pvalue if m else 1.
                pairs.append([split,kind,ref,n,saved.sum(),added.sum(),100*diff.mean(),*ci,p,common.sum(),*both('distance'),*both('effort')])
    z=pd.concat(counts);z.to_csv(out/'interaction_counts.csv',index=False)
    y=pd.DataFrame(pairs,columns='split type reference n saved added pp low high exact_p both_clear full_progress ref_progress full_effort ref_effort'.split())
    y.to_csv(out/'interaction_paired.csv',index=False)
    print(z.query("type=='both' and split!='pilot'")[['split','policy','ego','background','contact','changed','calls','braked']].to_string(index=False))
    print(y.query("type=='both' and split=='test'").round(3).to_string(index=False))
if __name__=='__main__':summary()
