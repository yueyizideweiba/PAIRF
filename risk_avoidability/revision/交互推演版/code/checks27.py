"""Checks on packaged CSV data and the decomposition. Does not require a simulator."""
from pathlib import Path
import sys, numpy as np, pandas as pd
from scipy.stats import binomtest
D=Path(sys.argv[1]).resolve()
def simset(name):
    f=pd.read_csv(D/'release'/(name+'.csv'))
    assert not f.duplicated(['method','scene']).any()
    f['hit']=(f['first']>=0)
    assert (f.hit==(f.ego.astype(bool)|f.bg.astype(bool))).all()
    assert (f.finish==((~f.hit)&(f.end_E>=40.))).all()
    f['newpair']=f.events.fillna('').str.split().map(lambda a:{p.split('@')[0] for p in a})
    base=f[f.method=='full'].set_index('scene').sort_index()
    ans=[]
    for m,q in f.groupby('method'):
        q=q.set_index('scene').sort_index()
        assert q.index.equals(base.index)
        added=int((base.hit&~q.hit).sum());removed=int((~base.hit&q.hit).sum())
        egoadd=int(((base.ego>0)&(q.ego==0)).sum())
        new=sum(len(x-y) for x,y in zip(base.newpair,q.newpair));gone=sum(len(y-x) for x,y in zip(base.newpair,q.newpair))
        ans.append(dict(group=name,mode=m,n=len(q),hit=q.hit.sum(),ego=q.ego.sum(),bg=q.bg.sum(),finish=q.finish.sum(),full_avoided=removed,full_introduced=added,full_ego_added=egoadd,full_pairs_gone=gone,full_pairs_new=new,exact_p=binomtest(added,added+removed).pvalue if added+removed else 1.))
    return ans
out=pd.DataFrame([z for x in ['demo','panel','repeat','check','revisit','blind'] if (D/'release'/(x+'.csv')).is_file() for z in simset(x)])
print(out.to_string(index=False))
out.to_csv(D/'release/paired.csv',index=False)
# Finite maximum identity and branch limits. Construct a strict example and check ties.
rng=np.random.default_rng(2730)
for n in [1,2,5,40,260]:
    s,h=rng.integers(0,10,(2,6000,n))
    c=np.minimum(s,h);p=s-c
    N,P,T=(x.max(1) for x in (c,p,s))
    assert ((N+P-T>=0)&(N+P-T<=np.minimum(N,P))).all()
    assert np.array_equal(((c==N[:,None])&(p==P[:,None])).any(1),N+P==T)
    assert np.array_equal(N+P-T,((N[:,None]-c)+(P[:,None]-p)).min(1))
print('30,000 bounded arrays including ties passed the identity, both inequalities and the equality criterion')
q=pd.read_csv(D/'public/review.csv')
print(q[q.kind=='total'].to_string(index=False))
assert q.query('kind=="total" and units=="frames"').iloc[0].mean_diff==0
