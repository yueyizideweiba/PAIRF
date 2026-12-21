"""Pair episodes within a suite. Report every discordant outcome.
Intervals are paired percentile resamples, conditional on the simulated design."""
import pandas as pd, numpy as np
from scipy.stats import binomtest
from pathlib import Path
root=Path(__file__).resolve().parent
raw=pd.concat([pd.read_csv(x,keep_default_na=False)for x in sorted((root/'results').glob('*.csv.gz'))])
assert len(raw)==4096*15 and not raw.duplicated(['seed','case','mode']).any()
raw['ego']=(raw['mask']&7)>0;raw['bg']=raw['mask']>=8;raw['hit']=raw['mask']>0
raw['clear']=raw['mask']==0;raw['hardbrake']=raw.hard>=4-1e-6;raw['time']=np.where(raw.hit,raw.stop*.08,np.nan)
raw['minimum']=raw.filter(regex='^min..$').min(axis=1)
raw['min_ego']=raw[['minEF','minER','minEC']].min(axis=1)
raw['shadow_E']=raw.bg&~raw.ego&(raw.shadow>0)
raw['R_first']=(raw.R<raw.C)&(raw.R<999)&(raw.C<999)
raw['C_first']=(raw.C<raw.R)&(raw.R<999)&(raw.C<999)
raw['intervention']=raw.action>0;raw['changed']=raw.edit>0;raw['rate']=raw.changed.astype(int)
raw['independent_R']=raw.independent>0
raw['late']=raw.stop.where(raw.hit)
raw['order_label']=raw.R_first.astype(int)-raw.C_first.astype(int)
def interval(a,b):
 minus=(a&~b).sum();plus=(b&~a).sum();n=len(a)
 z=rng.multinomial(n,[minus/n,plus/n,1-(plus+minus)/n],size=10000)
 lo,hi=np.percentile((z[:,1]-z[:,0])*100/n,[2.5,97.5])
 return dict(n=n,removed=minus,added=plus,net=plus-minus,pp=(plus-minus)*100/n,low=lo,high=hi,p=binomtest(plus,plus+minus).pvalue if plus+minus else 1)
rng=np.random.default_rng(7451)
keys=['seed','case']
totals=[];changes=[];failures=[]
for suite,g in raw.groupby('suite'):
 allq={m:h.set_index(keys).sort_index() for m,h in g.groupby('mode')}
 ref=allq['ego'];hold=allq['hold']
 for m,q in allq.items():
    assert q.index.equals(ref.index)
    q['new']=q.bg&~hold.hit
    if m=='ego':ref=q
 for m,q in allq.items():
    assert q.index.equals(ref.index)
    d=q['mask']!=ref['mask']
    order=(q.order_label*ref.order_label==-1)
    totals.append(dict(suite=suite,policy=m,n=len(q),**q['hit ego bg new passed hardbrake shadow_E intervention changed independent_R'.split()].sum().to_dict(),time=q.time.mean(),min_gap_median=q.minimum.median(),ego_gap_p05=q.min_ego.quantile(.05),min_after_clear=q.loc[~q.hit,'minimum'].median(),order_flip=order.sum(),**q['checks possible active peak rerank order affected backup correction pulse'.split()].sum().to_dict()))
    for b in ['ego','mean','single','drop','rigid','guard','late']:
        p=allq[b]
        fields=['hit','ego','bg','new','passed','hardbrake']
        different=q['mask']!=p['mask']
        common=q.hit&p.hit
        swaps=common&different
        a,bg=p['mask']//8,q['mask']//8
        for name in fields:
            changes.append(dict(suite=suite,baseline=b,method=m,outcome=name,**interval(p[name],q[name]),swaps=swaps.sum(),changed_t=(common&(q.stop!=p.stop)).sum(),sequence=(p.sequence!=q.sequence).sum(),new_pair=((bg&~a)>0).sum(),lost_pair=((a&~bg)>0).sum(),shadow_change=(q.shadow_E!=p.shadow_E).sum()))
        if b=='ego' or (b=='single' and m=='split') or (b=='mean' and m in ('guard','paired','late','gate')):
            bad=different|(q.passed!=p.passed)|(q.stop!=p.stop)|(q.shadow_E!=p.shadow_E)
            f=q[bad][['suite','mode','mask','time','min_ego','minimum','sequence','shadow_E','passed','R','C']].join(p[bad][['mask','time','sequence','shadow_E','passed','R','C']].add_prefix('base_'))
            f['baseline']=b;failures.append(f)
pd.DataFrame(totals).to_csv(root/'totals.csv',index=False)
pd.DataFrame(changes).to_csv(root/'tests.csv',index=False)
pd.concat(failures).to_csv(root/'discordant.csv.gz')
print(pd.DataFrame(totals).iloc[:,0:13].to_string(index=False))
print(pd.DataFrame(changes).query("baseline=='single' and method=='split' and outcome=='hit'").to_string(index=False))
