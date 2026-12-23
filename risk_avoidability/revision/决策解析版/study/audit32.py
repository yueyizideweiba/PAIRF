from analyze import read
import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import binomtest
p=Path(__file__).resolve().parent
def audit():
 h=read(p/'results')
 assert len(h)==24 and all(len(x)==16384 and x.index.is_unique and x.index.equals(h['hold'].index) for x in h.values())
 for k,x in h.items():
  x['minGap']=x[['minEF','minER','minEC','minFC','minFR','minRC']].min(axis=1)
  x['intervene']=x.action>0;x['RC']=x['mask']>=32;x['shadowE']=x.ego|(x.shadow>0)
  x['changed']=x.sequence!=h['ego'].sequence
  assert ((x.minGap<=0)==x.total).all()
 for d in ['confirmation','continuous']:
  folder=p.parent/'prior'/d/'results'
  if not folder.exists():
   import os
   folder=Path(os.environ['D'])/'study'/d/'results'
  for k,x in read(folder).items():
   if k in ['late','gate'] and d=='continuous':continue
   y=h[k].loc[x.index]
   for f in ['mask','stop','passed','sequence','hard','action']:assert (y[f]==x[f]).all(),(d,k,f,(y[f]!=x[f]).sum())
 print('Historical behavior matched. Groups 9–10 omit late/gate whose rules differ.')
 rng=np.random.default_rng(541794)
 total=[];tests=[];records=[];timing=[]
 for g in [*range(9,17),'dev','test']:
  group=h['ego'].index.get_level_values('suite')
  rows=group==g if isinstance(g,int) else (group<13 if g=='dev' else group>=13)
  a={k:z.loc[rows] for k,z in h.items()}
  for k,y in a.items():
   z=y.loc[y.total]
   total.append(dict(group=g,method=k,n=len(y),clear=(~a['hold'].total).sum(),**{key:int(y[key].sum()) for key in ['total','ego','other','new','RC','shadowE','passed','hardbrake','intervene','changed']},avgt=z.stop.mean()*.08,medg=y.minGap.median(),g05=y.minGap.quantile(.05),progress=y.progress.mean(),rerank=y.rerank.sum(),peak=y.peak.sum(),checks=y.checks.sum(),edits=y.edit.sum()))
   for t in [50,75,100,113]:
    timing.append([g,k,t*.08,int(((y.stop<=t)&y.total).sum()),int(((y.stop<=t)&y.ego).sum()),int(((y.stop<=t)&y.new).sum())])
  for target,bases in [('reserve',['stop','ego','guard','mean','absolute','release','window','budget','strict','half','isolated']),('stop',['ego']),('isolated',['ego']),('split',['single']),('release',['stop','ego'])]:
   y=a[target]
   for base in bases:
    x=a[base];diff=y.sequence!=x.sequence
    swaps=(y['mask']!=x['mask'])&y.total&x.total
    for key in ['ego','total','other','new','passed','hardbrake','shadowE','intervene']:
     rm=(x[key]&~y[key]).sum();add=(~x[key]&y[key]).sum()
     # Multinomial paired bootstrap, stratified by driver law within pooled groups.
     boot=np.zeros(20000)
     for v in x.index.get_level_values('suite').unique():
      a0=x.loc[v,key];a1=y.loc[v,key];u=(a0&~a1).sum();w=(~a0&a1).sum()
      b=rng.multinomial(len(a0),np.array([u,w,len(a0)-u-w])/len(a0),size=len(boot))
      boot+=b[:,1]-b[:,0]
     tests.append(dict(group=g,base=base,target=target,key=key,removed=rm,added=add,delta=add-rm,lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),p=binomtest(add,rm+add).pvalue if rm+add else 1,changed=diff.sum(),replaced=swaps.sum()))
    if isinstance(g,int):
     select=(y['mask']!=x['mask'])|(x.stop!=y.stop)|(x.passed!=y.passed)
     f=['mask','stop','passed','minER','minEC','minRC','sequence','hard','progress']
     z=x.loc[select,f].add_prefix('old_').join(y.loc[select,f].add_prefix('new_'))
     z['base']=base;z['target']=target;records.append(z)
 for name,a in [('totals',total),('paired',tests),('failures',pd.concat(records).reset_index()),('timing',pd.DataFrame(timing,columns=['group','method','time','total','ego','new']))]:
  pd.DataFrame(a).to_csv(p/(name+'.csv'),index=False,float_format='%.8g')
 print(pd.DataFrame(total).query("group=='test'").iloc[:,:13].to_string(index=False))
if __name__=='__main__':audit()
