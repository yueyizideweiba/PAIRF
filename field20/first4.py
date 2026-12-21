"""First events by participants; a competing event censors the other pairs."""
from pathlib import Path
from scipy.stats import binomtest
import pandas as pd
s=Path(__file__).resolve().parent/'study'
rows=[]
for cohort,part in [('primary',pd.concat([pd.read_csv(p) for p in sorted((s/'assist4').glob('966*.csv'))])),('reentry',pd.read_csv(s/'return4.csv'))]:
    assert not (part.ego & part.bg).any()
    assert (part.hit==(part.ego|part.bg)).all()
    for col in ['hit','ego','bg','success']:
        z=part.pivot(index=['kind','case'],columns='policy',values=col)
        for key in ['brake','oldpair','nopair']:
            a,b=z[key],z['pair']
            lo=(a&~b).sum(); hi=(~a&b).sum()
            p=binomtest(lo,lo+hi).pvalue if lo+hi else 1.
            rows.append([cohort,col,key,'pair',len(a),a.sum(),b.sum(),lo,hi,p])
pd.DataFrame(rows,columns='cohort metric baseline candidate n baseline_count candidate_count baseline_only candidate_only two_sided_exact_p'.split()).to_csv(s/'first4.csv',index=False)
