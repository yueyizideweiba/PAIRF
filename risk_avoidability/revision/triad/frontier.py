"""Restrict intervention cost to a bounded increase over the reference's
model score. When its sample-wise transfer is excessive, improve transfer
only among motions satisfying that bound. Preserve feasibility when possible.
"""
from analysis_triad import *
def protect(w,h,valid,eta=.02,gamma=.02):
    _,_,_,ref=classify(w,valid)
    j=np.arange(len(ref));assert (ref>=0).all()
    center=w[j,ref]
    bound=np.where(center<=.05,np.minimum(.05,center+eta),center+eta)
    eligible=valid&(w<=bound[:,None])
    assert eligible[j,ref].all()
    # Leave compliant baseline unchanged. Resolve ties by lower W then effort.
    best=np.where(eligible,h,np.inf).min(1)
    pool=eligible&(h==best[:,None])
    a=order[np.where(pool,w,np.inf)[:,order].argmin(1)]
    chosen=np.where(h[j,ref]<=gamma,ref,a)
    assert np.all(h[j,chosen]<=h[j,ref]) and np.all(w[j,chosen]<=bound)
    return chosen
def main(test):
    d,q,_=collect(test);rows=[];marked=[]
    for domain in ['free','road']:
        mask=np.ones_like(q['road']) if domain=='free' else q['road']
        use=mask[:,0]
        idx=np.flatnonzero(use)
        ref=classify(q['w'][use],mask[use])[3]
        for eta in [0,.005,.01,.02,.05,.1,.2,1.]:
            a=protect(q['w'][use],q['h'][use],mask[use],eta)
            g=d.loc[use,keys].copy()
            g['a']=a;g['ref']=ref
            for k in ['hit','new','w','h']:
                g[k]=q[k][idx,a];g['ref_'+k]=q[k][idx,ref]
            g['eta']=eta;g['domain']=domain;g['site']=test
            rows.append([test,domain,eta,len(a),(a!=ref).sum(),g.hit.sum(),g.new.sum(),(g.h>.02).sum(),(g.ref_h>.02).sum(),
                         (g.ref_hit&~g.hit).sum(),(~g.ref_hit&g.hit).sum(),(g.ref_new&~g.new).sum(),(~g.ref_new&g.new).sum()])
            if eta in [0,.02]:marked.append(g)
    return pd.DataFrame(rows,columns='site domain eta n edits hits new excess initial saved added prevented created'.split()),pd.concat(marked)
if __name__=='__main__':
    a,b=map(pd.concat,zip(main(False),main(True)))
    print(a.head(16).to_string(index=False))
    a.to_csv(out/'frontier.csv',index=False);b.to_csv(out/'bounded.csv.gz',index=False)
