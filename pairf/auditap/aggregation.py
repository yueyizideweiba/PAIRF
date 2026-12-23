"""Reproduce Table 3 and compare matched readouts with recording-cluster resampling."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score as ap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
out=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else out.parent
pred=root/'predict'
a=pd.read_csv(pred/'replay_axis37.csv.gz',float_precision='round_trip')
assert np.array_equal(a.action.values,np.tile(np.arange(20),len(a)//20))
r=a.iloc[::20].reset_index(drop=True).copy()
r['recording']=r.ds+'_'+r.r.astype(str)
for key in ['w','wp']:
    w=a[key].to_numpy().reshape(-1,20)
    r[key+'br']=w[:,3];r[key+'lat']=w[:,[4,8]].min(-1)
s=pd.read_csv(pred/'ranking.csv.gz',float_precision='round_trip')
z=r.merge(s,on=['ds','r','e','f','group','hit'],validate='one_to_one')
assert len(z)==len(r)==len(s)
assert np.max(abs(z.w_x-z.w_y))<1.e-7
z=z.rename(columns={'w_x':'w'})
assert max(z.peak-z.w)<1.e-7
train=np.flatnonzero(z.group=='primary')
features=['w','wp','wbr','wlat','wpbr','wplat','peak']
for fold,(i,j) in enumerate([*((train[a],train[b]) for a,b in GroupKFold(5).split(train,groups=z.recording.values[train])),(train,np.flatnonzero(z.group!='primary'))]):
    assert not set(z.recording[i])&set(z.recording[j])
    z.loc[j,'fold']=fold
    for f,keys in [('LR1',['w']),('LR3',['w','wp','peak']),('LR7',features)]:
        X=logit(z[keys].values.clip(1.e-5,1-1.e-5))
        est=make_pipeline(StandardScaler(),LogisticRegression(C=.1)).fit(X[i],z.hit[i])
        z.loc[j,f]=est.predict_proba(X[j])[:,1]
def bootap(y,x,R,counts):
    # At each distinct score bin containing a positive, compute the cumulative precision
    # and the marginal number of positive examples; no interpolation at score ties.
    inv=pd.factorize(-x,sort=True)[0]
    K=counts.shape[1]
    tot=np.bincount((inv*K+R),minlength=K*(1+inv.max())).reshape(-1,K)
    inc=np.bincount((inv*K+R)[y],minlength=K*(1+inv.max())).reshape(-1,K)
    pos=inc.sum(1)>0
    A,B,C=[s[pos].astype(float) for s in [tot.cumsum(0),inc.cumsum(0),inc]]
    def each(f):
        m=f@A.T;h=f@B.T;v=f@C.T
        return ((h/m.clip(1)*v).sum(1)/h[:,-1].clip(1))
    assert abs(each(np.ones((1,K)))[0]-ap(y,x))<1.e-12
    return np.concatenate([each(t) for t in np.array_split(counts,20)])
stats=[];tests=[];base=pd.read_csv(pred/'table3.csv').set_index('group')
for g in ['primary','site','extra']:
    t=z.query('group==@g')
    y=t.hit.values.astype(bool)
    R=t.recording.factorize(sort=True)[0]
    K=R.max()+1
    counts=np.random.default_rng(2637).multinomial(K,np.full(K,1./K),size=20000)
    counts=counts[(counts@np.bincount(R[y],minlength=K))>0]
    maps=['w','peak','stable','glr','LR1','LR3','LR7']
    v={score:ap(y,t[score]) for score in maps}
    b={score:bootap(y,t[score].values,R,counts) for score in maps}
    for score in ['w','peak','stable','glr','LR7']:
        assert abs(v[score]-base.loc[g,'score' if score=='LR7' else score])<1.e-6,(g,score,v[score],base.loc[g])
    item=dict(group=g,n=len(t),positive=y.sum(),n_records=K,up=((t.w-t.peak)>1.e-7).sum(),max_err=max(t.peak-t.w),max_gain=max(t.w-t.peak),**v)
    stats.append(item)
    for p,q in [('w','peak'),('w','stable'),('w','glr'),('LR7','LR3'),('LR7','LR1')]:
        d=b[p]-b[q]
        lo,hi=np.quantile(d,[.025,.975])
        tests.append(dict(group=g,a=p,b=q,ap_diff=v[p]-v[q],lo=lo,hi=hi,n_valid=len(counts)))
for f,x in [('aggregate.csv',stats),('intervals.csv',tests)]:
    df=pd.DataFrame(x);df.to_csv(out/f,index=False);print(df.to_string(index=False))
z[['ds','r','e','f','recording','group','hit','fold','w','peak','LR1','LR3','LR7']].to_csv(out/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
