"""One unit = observed (dataset, recording, ego, frame). No mixing censored outcomes."""
from maneuver import *
from sklearn.metrics import average_precision_score as AP,roc_auc_score as AUC
from scipy.stats import binomtest
old=Path('revision/paper/study')
keys=['ds','r','e','f']
def collect(test):
    d=pd.read_csv(old/('heldout.csv' if test else 'benchmark.csv.gz'))
    doc=pd.concat([recorded(a,b) for a,b in d.groupby(['ds','r']).groups],ignore_index=True)
    assert len(doc)==len(d)*20 and not doc.duplicated(keys+['action']).any()
    z=doc.query('action==0').reset_index(drop=True)
    u=z[keys].merge(d,on=keys,validate='1:1')
    assert np.array_equal(u.label,z.hit)
    q={k:doc[k].to_numpy().reshape(-1,20) for k in ['w','road','g','h','hit','new','removed','margin']}
    assert np.all(q['h']+1.e-5>=q['g']) and np.all(q['g'][:,0]==0) and np.all(q['h'][:,0]==0)
    assert np.array_equal(doc.action.values,np.tile(np.arange(20),len(z)))
    score='path' if test else 'path0'
    a=pd.read_csv(out/('ea_site.csv' if test else 'ea_all.csv'))
    x=u.merge(a,on=keys,validate='1:1')
    ap=[]
    for name in ['EA',score,'ru' if test else 'ru0','conditional' if test else 'conditional0']:
        ap.append([test,name,len(x),x.label.sum(),int(np.isinf(x[name]).sum()),AP(x.label,x[name].rank()),AUC(x.label,x[name].rank())])
    print(ap)
    return z,q,pd.DataFrame(ap,columns='test model n positives inf ap auc'.split())

def summarize(test=False):
    z,q,ap=collect(test)
    ok=q['road']; W=q['w']
    sample=z[keys+['v','start','road','hit','n','w']].copy()
    counts=[];decisions=[]
    for mask,domain in [(np.ones_like(ok),'free'),(ok,'road')]:
        use=mask[:,0]
        for policy,filter_ in [('brake',brake),('turn',(B==0)),('single',brake|(B==0)),('full',True),('net',q['g']<=.02),('pair',q['h']<=.02)]:
            wc,we,status,a=classify(W,mask&filter_)
            assert (wc[use]>=we[use]).all() and (wc[use]<=W[use,0]).all()
            k=np.where(use)[0]
            g=sample.loc[use].copy()
            g['policy']=policy;g['domain']=domain;g['site']=test
            g['a']=a[k];g['phase']=status[k];g['wc']=wc[k];g['we']=we[k]
            for name in q:g['selected_'+name]=q[name][k,a[k]]
            g['steer']=L[a[k]]!=0;g['combo']=g.steer&(B[a[k]]>0)
            g['saved']=g.hit&~g.selected_hit;g['added']=~g.hit&g.selected_hit
            g['outside']=~g.selected_road
            assert g.selected_hit.sum()==g.hit.sum()-g.saved.sum()+g.added.sum()
            decisions.append(g)
            def record(gg,label):
                counts.append([test,domain,policy,label,len(gg),*np.bincount(gg.phase,minlength=4),*[gg[k].sum() for k in
                   ['hit','selected_hit','selected_new','saved','added','steer','combo','outside']]])
            record(g,'total')
            for ds,part in g.groupby('ds'):record(part,ds)
    return pd.concat(decisions),pd.DataFrame(counts,columns='site domain policy ds n safe warn critical fail hit after new saved add turn combo out'.split()),ap

def compare(v):
    results=[]
    for (site,domain),g in v.groupby(['site','domain']):
        for value in ['selected_hit','selected_new','unsolved']:
            d=g.assign(unsolved=g.phase.eq(3)).pivot(index=keys,columns='policy',values=value)
            for a,b in [('full','brake'),('full','single'),('net','full'),('pair','full'),('pair','net')]:
                plus=(d[a]&~d[b]).sum();minus=(d[b]&~d[a]).sum()
                r=(d[a].astype(int)-d[b].astype(int)).reset_index(name='change')
                r['n']=1;rr=r.groupby(['ds','r'])[['n','change']].sum()
                rng=np.random.default_rng(2271)
                agg=np.zeros((5000,2))
                for ds,dd in rr.groupby(level=0):
                    agg+=dd.to_numpy()[rng.integers(0,len(dd),(5000,len(dd)))].sum(1)
                lo,hi=np.quantile(100*agg[:,1]/agg[:,0],[.025,.975])
                results.append([site,domain,value,a,b,len(d),minus,plus,100*(plus-minus)/len(d),lo,hi])
    return pd.DataFrame(results,columns='site domain metric a b n minus plus pp lo hi'.split())
if __name__=='__main__':
    import sys
    data=[summarize(False)]
    if '--partial' not in sys.argv:data.append(summarize(True))
    v,c,ap=[pd.concat(z,ignore_index=True) for z in zip(*data)]
    v.to_csv(out/'decisions.csv.gz',index=False);c.to_csv(out/'policies.csv',index=False)
    ap.to_csv(out/'ap.csv',index=False)
    compare(v).to_csv(out/'differences.csv',index=False)
    print(c[c.ds=='total'].to_string(index=False))
