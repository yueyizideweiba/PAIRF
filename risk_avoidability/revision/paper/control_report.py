"""Paired inference at the base-condition level, keeping delay combinations together."""
from pathlib import Path
import pandas as pd
import numpy as np

out=Path(__file__).resolve().parent/'study'
keys=['case','delay','lag']
def table(split):
    d=pd.read_csv(out/f'control_{split}.csv.gz')
    if split in ('grid','continuous'):
        ref=pd.read_csv(out/('continuous_feedback.csv' if split=='continuous' else 'feedback.csv'))
        for name in ['idm','keep','discrete']:
            a=ref.query('policy==@name').set_index(keys).sort_index()
            b=d.query('policy==@name').set_index(keys).sort_index()
            if len(a):
                for k in ['front','rear','first','pulse','rear_gap','front_gap','speed','closing','rear_closing']:
                    np.testing.assert_allclose(a[k],b[k],equal_nan=True)
        d=pd.concat([d,ref.query("policy in ['selected','hybrid']")],ignore_index=True)
    assert not d.duplicated(keys+['policy']).any()
    return d
def report():
    rows=[];summ=[]
    for split in ['grid','continuous','shift','coast']:
        d=table(split)
        g=d.groupby('policy')
        z=g[['front','rear','any_hit','braked']].sum()
        z['n']=g.size()
        z['split']=split
        summ.append(z.reset_index())
        print(split,z.to_string())
        def lookup(key):
            return d.pivot(index=keys,columns='policy',values=key)
        v=lookup('any_hit')
        assert v.notna().all().all() and (v.groupby('case').size()==4).all()
        # One vector of paired differences per base condition
        m=len(v)//4
        b=np.random.default_rng(12581).integers(0,m,(5000,m))
        for name in v.columns:
            e=v.pairf.astype(int)-v[name].astype(int)
            x=e.groupby('case').mean().to_numpy()
            l,h=np.percentile(x[b].mean(1)*100,[2.5,97.5])
            valid=~(v.pairf|v[name])
            def means(key):
                q=lookup(key)[valid]
                return q.pairf.mean(),q[name].mean()
            row=[split,name,(e<0).sum(),(e>0).sum(),100*e.mean(),l,h,valid.sum(),*means('progress'),*means('effort'),*means('first_brake')]
            rows.append(row)
            if name in ('idm','hybrid','physical'):print(name,np.round(row[2:],3))
        print('front mismatch to earliest full', (lookup('front').pairf!=lookup('front').full).sum())
    pd.concat(summ).to_csv(out/'control_counts.csv',index=False)
    pd.DataFrame(rows,columns='split reference saved added delta_pp lo hi both_clear progress_pairf progress_ref effort_pairf effort_ref first_pairf first_ref'.split()).to_csv(out/'control_paired.csv',index=False)
if __name__=='__main__':report()
