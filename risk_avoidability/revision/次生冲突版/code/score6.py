"""Cross-recording scores. One-to-one keys required; labels are frozen."""
from warning import *
def recompute():
    folder=out/'fullsix'
    preds=pd.concat([pd.read_csv(f) for f in sorted(folder.glob('*.pred'))])
    print('road checks',len(preds),'fallback',preds.valid.eq(0).sum(),preds[['off0','off1','delta']].sum())
    z=pd.concat([pd.read_csv(f) for f in sorted(folder.glob('*.csv'))])
    d=data().merge(z,on=keys,validate='1:1')
    assert len(d)==20804 and np.allclose(d.v1,d.old)
    print('flips',((d.raw<=.05)!=(d.gated<=.05)).sum(),abs(d.raw-d.gated).gt(1e-6).sum(),'positive',d.truth.sum())
    res=[]
    for name in ['raw','gated','v1','refresh','TTC','RSS','EA','GSSM']:
        for ds,g in d.groupby('ds'):
            a=np.zeros(len(g),bool)
            for r in g.r.unique():
                neg=g.loc[g.r.ne(r)&g.truth.eq(0),name].to_numpy()
                t=np.sort(neg)[-(len(neg)//10+1)]
                a[g.r.eq(r)]=g.loc[g.r==r,name]>t
            res.append([name,ds,*count(g,a),AP(g.truth,g[name]),AUC(g.truth,g[name])])
    v=pd.DataFrame(res,columns='name ds n intervals tpr fpr tdcr ttw cover ap auc'.split())
    v.to_csv(out/'score6.csv',index=False)
    print(v.groupby('name').mean(numeric_only=True).round(5).to_string())
    print(v[v.name.isin(['raw','gated'])].round(4).to_string(index=False))
if __name__=='__main__':recompute()
