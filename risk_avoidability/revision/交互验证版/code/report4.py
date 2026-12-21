import json,pandas as pd,numpy as np
from pathlib import Path
from scipy.stats import binomtest
out=Path(__file__).parent/'study'
def paired(u,v):
 g=int(((u==1)&(v==0)).sum());l=int(((u==0)&(v==1)).sum())
 return g,l,binomtest(g,g+l).pvalue if g+l else 1.
def report(save=False):
 data=[]
 for f in sorted(Path('log').glob('*.json')):
  r=json.loads(f.read_text());j,t,b=f.stem.split('_')
  r.update(method=t,bg=b);data.append(r)
 raw=pd.DataFrame(data)
 if save:raw.to_csv(out/'all_puffer4.csv',index=False)
 z=raw[raw.n.notna()]
 for b in ['idm','ppo']:
  u=z[(z.j>=32)&(z.bg==b)]
  if not len(u):continue
  print(b,u.shape,'skipped',u.n.isna().sum());print(u.groupby('method').agg({'j':'count','hit':'sum','out':'sum','goal':'sum','v':'mean','comfort':'mean','changed':'sum','pair':'sum'}).round(3))
  q=u.pivot(index='j',columns='method',values='hit')
  if 'joint' in q and 'field' in q:
   print('field→joint',paired(q.field,q.joint),q.index[q.field+q.joint==1].tolist())
   print('affected',len(u[(u.method=='joint')&(u.pair>0)]))
  if save:
   assert u.scenario.notna().all() and u.j.nunique()==u.scenario.nunique() and (u.groupby('j').n.nunique()==1).all()
   v=raw[(raw.j>=32)&(raw.bg==b)]
   assert v.j.nunique()==(320 if b=='idm' else 96) and v.groupby('j').n.count().isin([0,6 if b=='idm' else 4]).all()
   assert not q.isna().any().any()
 if save:z.to_csv(out/'puffer4.csv',index=False)
def stress():
 z=pd.concat([pd.read_csv(f)for f in sorted((out/'stress4').glob('91164*.csv'))])
 u=z.pivot(index=['kind','case'],columns='policy',values='hit')
 for k,q in [('all',u),('new',u.loc[['abort','cutbrake']])]:
  print(k, q.sum().to_dict(),[paired(q[col],q.pair) for col in ['brake','oldpair','nopair']])
  print('gain',q.index[q.nopair&~q.pair].tolist()[:10],'loss',q.index[~q.nopair&q.pair].tolist()[:10])
 print(z.groupby('policy')[['hit','ego','success','steer','effort']].agg({'hit':'sum','ego':'sum','success':'sum','steer':'sum','effort':'mean'}))
if __name__=='__main__':
 import sys
 report('--save' in sys.argv);stress()
