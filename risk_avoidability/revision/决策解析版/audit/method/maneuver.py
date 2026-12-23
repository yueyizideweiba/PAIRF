"""Factor the admissible action set while keeping Eq. 9 and the self-score bound fixed."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
src=Path(__file__).resolve().parent/'inputs'
a=pd.read_csv(src/'main.csv.gz')
extra=pd.read_csv(src/'extra.csv.gz')
b=np.tile(np.arange(4)*2.,5)
lat=np.repeat([0.,1.8,-1.8,3.5,-3.5],4)
order=np.argsort(b*b+lat*lat,kind='stable')
cost=.008*((b/6)**2+np.repeat([0,.25,.25,1,1],4))
mild=(b<=2)&(abs(lat)<=1.8)
def best(ok,cost):
    return order[np.argmin(np.where(ok,cost,np.inf)[:,order],axis=1)]
def choose(W,H,road,cap=True):
    assert road[:,0].all()
    safe=(road&mild&(W<=.05)).any(1)
    floor=np.where(road,W,np.inf).min(1)
    ok=road&(~safe[:,None]|mild)&(W<=np.where(floor<=.05,.05,floor+.02)[:,None])
    r=best(ok,cost+W)
    if cap:ok=ok&(W<=W[np.arange(len(r)),r,None])
    z=best(ok,cost+W+H)
    return np.where(W[:,0]<=.05,0,z)
def stats(name,q):
    keep=q.road.to_numpy()[::20]
    w,h,wp,hp,road,contact,new=[q[c].to_numpy().reshape(-1,20)[keep] for c in ('w','h','wp','hp','road','hit','new')]
    F=.5*(w+wp);H=.5*(h+hp);i=np.arange(len(F))
    a={key:choose(F,H,road&mask)for key,mask in [('brake',lat==0),('steer',b==0),('exclusive',(b==0)|(lat==0)),('all',np.ones(len(lat),bool))]}
    a['brakeLoose']=choose(F,H,road&(lat==0),False)
    print(name,'n',len(F),'brake changed with cap',sum(a['brakeLoose']!=a['brake']))
    full=a['all'];y=contact[i,full]
    print('mixed selected',sum((b[full]>0)&(lat[full]!=0)))
    for method,r in a.items():
        m=contact[i,r]
        print(method,'contact',sum(m),'new',sum(new[i,r]),'vs full removed',sum(m&~y),'added',sum(y&~m),'actions differ',sum(r!=full))
    rec=q.recording.to_numpy()[::20][keep]
    rng=np.random.default_rng(98344)
    for k in ('brake','exclusive'):
        d=contact[i,a[k]].astype(int)-y.astype(int)
        r=pd.DataFrame({'rec':rec,'d':d}).groupby('rec').d.sum()
        s=rng.choice(r.values,size=(20000,len(r))).sum(1)
        print(k,'minus full, recordings improved/same/worse',sum(r>0),sum(r==0),sum(r<0),'net',sum(r),'recording-bootstrap 95%',np.quantile(s,[.025,.975]),'recording sign p',binomtest(sum(r>0),sum(r!=0)).pvalue if any(r!=0) else 'na')
for name,q in [('main',a[~a.site]),('site',a[a.site]),('extra',extra)]:stats(name,q)
