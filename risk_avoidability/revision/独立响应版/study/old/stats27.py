import numpy as np,pandas as pd,sys,os
from pathlib import Path
from scipy.stats import binomtest
base=Path(__file__).resolve().parent
def read(name):
 files=sorted((base/'results').glob(name+'_*.csv.gz'))
 df=pd.concat([pd.read_csv(f) for f in files])
 assert not df.duplicated(['kind','seed','case','mode']).any()
 df['override']=df.changed>0
 df['group']=np.select([df.kind.isin('distance stagger recheck both'.split()),df.kind.str.startswith('soft')],['distance','smooth'],'idm')
 return df
def stats(name):
 df=read(name)
 results=[]
 for g,d in [('all',df),*df.groupby('group'),*[('case_'+k,d) for k,d in df.groupby('kind')]]:
  methods={k:v.set_index(['kind','seed','case']).sort_index() for k,v in d.groupby('mode')}
  ref=methods['ref'];hold=methods['hold']
  for k,f in methods.items():
   assert f.index.equals(ref.index) and (f.hit==(f.ego|f.bg)).all() and (f.new==(f.bg&~hold.hit)).all()
   ec=['rear','front','other']
   z=dict(batch=name,group=g,mode=k,n=len(f),clear=int((~hold.hit).sum()),**f['hit ego bg new added saved override success'.split()].sum().to_dict())
   z['ego_diff']=int(((f[ec]!=ref[ec]).any(axis=1)|(f.ego&ref.ego&(f.stop!=ref.stop))).sum())
   for b in ['ref','drop','direct','worst','tail']:
    if b not in methods:continue
    for x in ['hit','new']:
     a=f[x];r=methods[b][x]
     n0,n1=int((~a&r).sum()),int((~r&a).sum())
     z.update({b+'_'+x+'_lost':n0,b+'_'+x+'_gain':n1,b+'_'+x+'_p':binomtest(n0,n0+n1).pvalue if n0+n1 else 1.})
   results.append(z)
 q=pd.DataFrame(results)
 q.to_csv(base/(name+'_counts.csv'),index=False,float_format='%.8g')
 print(q[q.group.isin(['all','distance','smooth','idm'])].iloc[:,:14].to_string(index=False))
if __name__=='__main__':
 for name in sys.argv[1:]:stats(name)
