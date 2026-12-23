"""Independent checks of paired outcomes, competing events and ranks."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
root=Path(__file__).resolve().parent
rng=np.random.default_rng(761049)
old=[];order=[];failed=[];first=[]
def effect(x,y):
 n=len(x);u=(x&~y).sum();v=(y&~x).sum();t=rng.multinomial(n,[u/n,v/n,1-(u+v)/n],size=10000)
 l,h=np.percentile((t[:,1]-t[:,0])*100/n,[2.5,97.5])
 return dict(n=n,before=x.sum(),after=y.sum(),removed=u,added=v,net=v-u,low_pp=l,high_pp=h,p=binomtest(u,u+v).pvalue if u+v else 1.)
for group,n in [('aligned',10368),('forward',9216),('shield',4608),('priority',4608)]:
 g=pd.concat([pd.read_csv(p)for p in sorted((root/'old/results').glob(group+'_*.csv.gz'))])
 assert len(g)==n*8 and not g.duplicated(['seed','kind','case','mode']).any()
 m={k:d.set_index(['seed','kind','case']).sort_index() for k,d in g.groupby('mode')}
 for k,d in m.items():
    assert d.index.equals(m['ref'].index)
    assert np.array_equal(d.new.astype(bool), d.bg.astype(bool)&~m['hold'].hit.astype(bool))
    for ref in (['ref','drop','direct'] if group=='aligned' else ['ref']):
     for f in ('hit','ego','bg','new','success'):
      old.append(dict(batch=group,reference=ref,rule=k,metric=f,**effect(m[ref][f].astype(bool),d[f].astype(bool))))
pd.DataFrame(old).to_csv(root/'paired_prior.csv',index=False)
for tag in ['.','extended','anticipatory','continuous','confirmation']:
 g=pd.concat([pd.read_csv(p,keep_default_na=False)for p in sorted((root/tag/'results').glob('*.csv.gz'))])
 for s,data in g.groupby('suite'):
  m={k:d.set_index(['seed','case']).sort_index()for k,d in data.groupby('mode')}
  for k,d in m.items():
    a=m['ego']
    both=(d.R<999)&(d.C<999)&(a.R<999)&(a.C<999)
    switch=both&((d.R-d.C)*(a.R-a.C)<0)
    assert len(a)==2048 and d.index.equals(a.index)
    order.append(dict(suite=s,rule=k,n=len(a),R_and_C_at_center=( (d.R<999)&(d.C<999)).sum(),both_observed=both.sum(),flipped=switch.sum(),order_prediction_steps=d.order.sum(),decision_steps=d.checks.sum(),ego_censored=((d['mask']>=8)&((d['mask']&7)==0)&(d.shadowStep>0)).sum(),brake_rate=(d.hard>=4-1e-6).mean(),intervention_rate=(d.action>0).mean(),edited_rate=(d.edit>0).mean()))
  for left,right in [('ego','guard'),('ego','gate'),('ego','level'),('drop','paired'),('mean','guard'),('single','split'),('late','gate'),('short','guard')]:
    if left not in m or right not in m:continue
    a,b=m[left],m[right]
    q=(a.sequence!=b.sequence);dis=a['mask']!=b['mask']
    z=a.loc[q,['sequence','mask','stop','R','C','shadowStep','passed','hard']].add_prefix('before_').join(b.loc[q,['sequence','mask','stop','R','C','shadowStep','passed','hard']].add_prefix('after_'))
    z['first_step_s']=[round(next((i for i,(u,v)in enumerate(zip(c,e)) if u!=v),min(len(c),len(e)))*.4,2)for c,e in zip(z.before_sequence,z.after_sequence)]
    z['suite']=s;z['left']=left;z['right']=right
    failed.append(z)
    first.append(dict(suite=s,left=left,right=right,episodes_changed=q.sum(),contact_pair_changed=dis.sum(),contact_presence_changed=((a['mask']>0)!=(b['mask']>0)).sum(),contact_time_changed=((a['mask']>0)&(b['mask']>0)&(a.stop!=b.stop)).sum()))
pd.DataFrame(order).to_csv(root/'order.csv',index=False)
pd.DataFrame(first).to_csv(root/'propagation.csv',index=False)
pd.concat(failed).to_csv(root/'interventions.csv.gz')
print('Prior episode pairing, observed crossing order and action propagation verified')
