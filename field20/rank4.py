"""Recorder-grouped cross fitting. Fixed linear features derived from predictions only."""
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.special import logit
o=Path(__file__).parent/'study'
def dataset():
 def reduce(a):
  assert np.array_equal(a.action,np.tile(np.arange(20),len(a)//20))
  z=a.iloc[::20].copy().reset_index(drop=True)
  for k in ['w','wp']:
   w=a[k].values.reshape(-1,20)
   z[k+'br']=w[:,3];z[k+'lat']=w[:,[4,8]].min(-1)
  return z
 u=reduce(pd.read_csv(o/'actions3.csv.gz'))
 h=reduce(pd.concat([pd.read_csv(f) for f in sorted((o/'v3').glob('*.rep.gz'))],ignore_index=True))
 a=pd.concat([u.assign(split=np.where(u.site,'site','main')),h.assign(split='more')],ignore_index=True)
 a['rec']=a.ds+'_'+a.r.astype(str)
 assert a.groupby('rec').split.nunique().max()==1
 return a
def perform():
 a=dataset()
 cols=['w','wp','wbr','wlat','wpbr','wplat','peak']
 x=logit(a[cols].values.clip(1.e-5,1-1.e-5))
 train=np.flatnonzero(a.split=='main')
 splits=GroupKFold(5).split(train,groups=a.rec.values[train])
 L=[(train[i],train[j]) for i,j in splits]+[(train,np.flatnonzero(a.split!='main'))]
 for i,j in L:
  assert not set(a.rec[i])&set(a.rec[j])
  model=make_pipeline(StandardScaler(),LogisticRegression(C=.1)).fit(x[i],a.hit[i])
  a.loc[j,'score']=model.predict_proba(x[j])[:,1]
 for s,z in a.groupby('split'):
  print(s,len(z),z.hit.sum(),{k:round(float(ap(z.hit,z[k])),5) for k in ['w','stable','peak','score']},flush=True)
 a.to_csv(o/'rank4.csv.gz',index=False)
if __name__=='__main__':perform()
