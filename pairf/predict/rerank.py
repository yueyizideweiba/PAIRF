"""Apply the predefined seven-feature reranking baseline to like-for-like scores."""
import pandas as pd,numpy as np
from pathlib import Path
from scipy.special import logit
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
d=Path(__file__).resolve().parent
a=pd.read_csv(d/'replay_axis37.csv.gz')
x=a.iloc[::20].reset_index(drop=True).copy()
x['recording']=x.ds+'_'+x.r.astype(str)
for key in ['w','wp']:
    w=a[key].to_numpy().reshape(-1,20)
    x[key+'br']=w[:,3];x[key+'lat']=w[:,[4,8]].min(-1)
rank=x.merge(pd.read_csv(d/'ranking.csv.gz').drop(columns='w'),on=['ds','r','e','f','group','hit'],validate='one_to_one')
assert len(rank)==len(x)
features=logit(rank[['w','wp','wbr','wlat','wpbr','wplat','peak']].values.clip(1.e-5,1-1.e-5))
train=np.flatnonzero(rank.group=='primary')
for i,j in [*((train[a],train[b]) for a,b in GroupKFold(5).split(train,groups=rank.recording.values[train])),(train,np.flatnonzero(rank.group!='primary'))]:
    assert not set(rank.recording[i])&set(rank.recording[j])
    est=make_pipeline(StandardScaler(),LogisticRegression(C=.1)).fit(features[i],rank.hit[i])
    rank.loc[j,'score']=est.predict_proba(features[j])[:,1]
res=pd.DataFrame([dict(group=g,n=len(t),positives=t.hit.sum(),**{k:average_precision_score(t.hit,t[k]) for k in ['glr','stable','peak','w','score']}) for g,t in rank.groupby('group')])
print(res.to_string(index=False))
res.to_csv(d/'table3.csv',index=False)
