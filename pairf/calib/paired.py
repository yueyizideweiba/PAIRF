"""Paired bootstrap conditional on the frozen split and thresholds."""
from pathlib import Path
import numpy as np,pandas as pd
here=Path(__file__).resolve().parent
records=pd.read_csv(here/'byrecording.csv').query("subset=='all' and part!='cal'")
rng=np.random.default_rng(2626)
stat=[]
for part in ['main','site','extra','test']:
    x=records if part=='test' else records[records.part==part]
    assert x.n_rec.eq(1).all() and x.duplicated(['dataset','r']).sum()==0
    order=rng.integers(len(x),size=(20000,len(x)))
    true=x.truth_contact.values;n=x.n.values
    for target,denom in [('outside',n),('missed_contacts',true),('false_alerts',n-true)]:
        for a,b in [('0','q'),('0','30'),('q','30')]:
            before=x[target+'_'+a].values
            after=x[target+'_'+b].values
            delta=after-before
            val=100*delta.sum()/denom.sum()
            boot_den=denom[order].sum(1)
            ok=boot_den>0
            replicate=100*delta[order].sum(1)[ok]/boot_den[ok]
            lo,hi=np.quantile(replicate,[.025,.975])
            stat.append(dict(part=part,outcome=target,ref=a,policy=b,denominator=denom.sum(),events_ref=before.sum(),events_after=after.sum(),arms_less=(delta<0).sum(),arms_more=(delta>0).sum(),n_rec=len(x),delta_pp=val,CI_low=lo,CI_high=hi,reps=ok.sum()))
p=pd.DataFrame(stat)
p.to_csv(here/'paired.csv',index=False)
print(p[p.part.eq('test')].round(4).to_string(index=False))
