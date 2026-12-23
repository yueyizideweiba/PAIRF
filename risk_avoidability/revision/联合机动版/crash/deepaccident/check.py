import pandas as pd,numpy as np,glob
def data(q):
 files=sorted(glob.glob('out/'+q+'_*.csv'))
 if not files:return pd.read_csv(q+('.csv' if q=='screen' else '.csv.gz'))
 x=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
 x['early']=x.n1-x.n0
 if q!='screen':
  x['combo']=(x.b>0)&(x.l!=0)
  x['changed']=x['index']!=0
 return x
if __name__=='__main__':
 screen=data('screen')
 v=data('result')
 print(screen.groupby(['kind','early','code']).size())
 print(v[v.delay==.7].groupby(['kind','early','method'])[['hit','primary','other','combo','changed','roadfailed']].sum())
 print(v[(v.method=='full')&(v.kind=='mutual')&(v.l!=0)][['uid','ego','partner','n0','n1','delay','b','l','hit','min_gap','risk']].round(3).to_string(index=False))
