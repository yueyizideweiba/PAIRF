"""Audit phase, exposure and transfer at the scheduled working points."""
from warning import data,out,keys
import pandas as pd
from decision import select
import numpy as np
def analytic():
    a=data()
    a['floor']=(a.unknown>.05)&(a.unknown<=.5)
    a['match']=abs(a.refresh-a.v1)<=1.e-5
    a['low']=a.refresh<=np.where(a.floor,a.unknown,.05)
    a['flips']=a.low & a.veto
    a['pos']=a.flips & (a.truth>0)
    a['neg']=a.flips & (a.truth==0)
    d=a.groupby('ds')[['match','floor','veto','flips','pos','neg']].sum()
    print(d);print(d.sum())
    d.to_csv(out/'gate_summary.csv')
def compare_road(test):
    metadata=pd.read_csv(out/'decisions.csv.gz')
    g=metadata[(metadata.site==test)&(metadata.policy=='full')&(metadata.domain=='road')].copy()
    trace=pd.read_csv(out/'stress.csv.gz')
    y=trace.query("source=='base' and method=='protect' and site==@test")
    d=g.merge(y,on=keys,validate='1:1',suffixes=('','_tier'))
    assert np.all(d.phase==d.phase_tier)
    d['edit']=d.a!=d.a_tier
    d['worse']=d.hit_tier&~d.selected_hit;d['better']=d.selected_hit&~d.hit_tier
    d['less']=d.selected_new&~d.new;d['more']=d.new&~d.selected_new
    print('site',test,d.groupby('phase')[['edit','worse','better','less','more']].sum())
    assert (d.w_tier<=d.selected_w+.020001).all() and (d.h<=d.selected_h+1.e-6).all()
    mask=(d.phase==1)|(d.phase==2)
    d['any']=d.hit_tier.astype(int)-d.selected_hit.astype(int)
    d['extra']=d.new.astype(int)-d.selected_new.astype(int)
    d['n']=1
    agg=np.zeros((5000,3));rng=np.random.default_rng(2271)
    for ds,t in d.groupby('ds'):
        mat=t.groupby('r')[['n','any','extra']].sum().to_numpy()
        agg+=mat[rng.integers(0,len(mat),(5000,len(mat)))].sum(axis=1)
    print(np.quantile(100*agg[:,1:]/agg[:,:1],[.025,.975],axis=0))
    if test:
        q=trace.query("source=='stress' and method=='unrestricted' and site")
        pairs=g.merge(q,on=keys,validate='1:1',suffixes=('','_stress'))
        print('retained errors',((pairs.selected_hit)&(pairs.hit_stress)&pairs.phase.isin([1,2])&pairs.phase_stress.isin([1,2])).sum())
    return d
if __name__=='__main__':
    analytic()
    x=pd.concat([compare_road(k) for k in (False,True)])
    x.to_csv(out/'integrated.csv.gz',index=False)
