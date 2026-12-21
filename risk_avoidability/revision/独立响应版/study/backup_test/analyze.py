from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
d=Path(__file__).resolve().parent
def read(folder,s):
 z=pd.concat([pd.read_csv(p,keep_default_na=False) for p in sorted((folder/'results').glob(f'{s}-*.csv.gz'))])
 assert z.suite.eq(s).all() and z.seed.nunique()==4
 m={k:g.set_index(['seed','case']).sort_index() for k,g in z.groupby('mode')}
 for k,g in m.items():
    assert len(g)==2048 and g.index.is_unique
    g['hit']=g['mask']>0;g['ego']=(g['mask']&7)>0;g['bg']=g['mask']>=8;g['new']=g.bg&(m['hold']['mask']==0)
    g['emergency']=g.hard>=4-1e-6
 return m
rng=np.random.default_rng(920132)
t=[];rows=[]
for s in (9,10,11,12):
 x=read(d,s);y=read(d.parent/('continuous' if s<11 else 'confirmation'),s)
 pd.testing.assert_frame_equal(x['hold'],y['hold'],check_exact=True)
 for k in ('guard','ego','short','gate'):
    a,b=x[k],y[k];assert a.index.equals(b.index) and a.backup.eq(0).all()
    diff=(a['mask']!=b['mask'])|(a.stop!=b.stop)|(a.passed!=b.passed)|(a.emergency!=b.emergency)
    cols=['mask','stop','minEF','minER','minEC','minFR','minFC','minRC','passed','emergency','sequence','new','shadow']
    rows.append(a.loc[diff,cols].add_prefix('off_').join(b.loc[diff,cols].add_prefix('on_')).assign(suite=s,policy=k))
    for f in ('ego','hit','bg','new','passed','emergency'):
      p=a[f].astype(bool);q=b[f].astype(bool);u=(p&~q).sum();v=(q&~p).sum();n=len(p)
      z=rng.multinomial(n,[u/n,v/n,1-(u+v)/n],size=10000)
      l,h=np.percentile((z[:,1]-z[:,0])*100/n,[2.5,97.5])
      t.append(dict(suite=s,policy=k,metric=f,n=n,off=p.sum(),on=q.sum(),removed=u,added=v,net=v-u,low_pp=l,high_pp=h,p=binomtest(u,u+v).pvalue if u+v else 1,sequence_changes=(a.sequence!=b.sequence).sum()))
pd.DataFrame(t).to_csv(d/'effects.csv',index=False)
pd.concat(rows).to_csv(d/'disagreements.csv.gz')
