"""Post-hoc verification on the screened records. Never used by the planners or the inclusion test."""
import numpy as np,pandas as pd,gzip,json,hashlib
from pathlib import Path
N=Path(__file__).parent/'study/nine'
raw=pd.concat([pd.read_csv(N/f'screen_{i}.csv') for i in (672,888)])
hashes={int(i):s for i,_,_,s in [r.split() for r in (N.parent.parent/'input9.txt').read_text().splitlines()[:-1]]}
with gzip.open(N/'trials.jsonl.gz','rt') as h:data=pd.DataFrame(json.loads(r) for r in h)
ids=set(data.dropna(subset='hit').j)
def boxes(q,cv):
    x=np.array([[v[k] for k in ['x','y','z']] for v in q['position'][:51]])
    h=np.array(q['heading'][:51])
    valid=np.array(q['valid'][:51],bool)
    if cv:
        x[:,:2]=x[0,:2]+np.arange(51)[:,None]*.1*np.array([q['velocity'][0][k] for k in ['x','y']])
        x[:,2]=x[0,2];h[:]=h[0];valid[:]=valid[0]
    return x,h,valid
def sat(a,b,cv):
    x,h,v=boxes(a,cv);y,k,w=boxes(b,cv)
    c=np.abs(np.cos(k-h));s=np.abs(np.sin(k-h))
    dx,dy,dz=(x-y).T
    def gap(u,z,h):
        return np.maximum(np.abs(dx*np.cos(h)+dy*np.sin(h))-.5*(u['length']+z['length']*c+z['width']*s),np.abs(dy*np.cos(h)-dx*np.sin(h))-.5*(u['width']+z['width']*c+z['length']*s))
    return np.where(v&w&(abs(dz)<=2.5),np.maximum(gap(a,b,h),gap(b,a,k)),np.inf)
out=[]
for q in raw.itertuples():
    buf=gzip.open('raw/%03d.json.gz'%q.j).read()
    assert hashlib.sha256(buf).hexdigest()==hashes[q.j]
    if q.j not in ids:continue
    y=json.loads(buf);e=y['objects'][q.ego];o=y['objects'][q.other]
    assert e['valid'][0] and o['valid'][0]
    g,h=sat(e,o,True),sat(e,o,False)
    out.append(dict(j=q.j,ego=q.ego,other=q.other,start=g[0],cv_min=g[1:].min(),measured_min=h[1:].min(),covered=np.isfinite(h).sum(),at=int(g.argmin())))
a=pd.DataFrame(out)
a.to_csv(N/'check_conflict.csv',index=False)
print(len(a),(a.start<=0).sum(),(a.cv_min<=0).sum(),(a.measured_min<=0).sum(),(a.covered==51).sum(),(a.measured_min<=1.5).sum())
