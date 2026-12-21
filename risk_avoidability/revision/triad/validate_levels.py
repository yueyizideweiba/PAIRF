"""Report actual fixed-path outcomes by predicted phase, not just phase frequencies."""
from frontier import *
if __name__=='__main__':
    d=pd.read_csv(out/'decisions.csv.gz').query("domain=='road' and policy=='full'")
    g=d.groupby(['site','phase']).agg(n=('hit','size'),hold=('hit','sum'),after=('selected_hit','sum'),new=('selected_new','sum'),saved=('saved','sum'),n_turn=('steer','sum'),comb=('combo','sum'))
    print(g.to_string())
    g.to_csv(out/'by_level.csv')
    for test in (False,True):
        z,q,_=collect(test);idx=np.where(q['road'][:,0])[0]
        w,h,road=[q[k][idx] for k in ('w','h','road')]
        wc,we,phase,a=classify(w,road)
        co=road&((wc[:,None]>.05)|comfort)
        assert np.array_equal(a,classify(w,co)[-1])
        y=[]
        for eta in [0,.005,.01,.02,.05,.10,.2,1]:
            j=np.arange(len(w))
            x=protect(w,h,co,eta)
            b=protect(w,h,road,eta)
            assert np.all(w[j,x]<=w[j,a]+eta) and np.all(h[j,x]<=h[j,a])
            assert (comfort[x[wc<=.05]]).all()
            y.append([eta,(a!=x).sum(),(x!=b).sum(),(h[j,x]>.02).sum(),q['hit'][idx,x].sum(),q['new'][idx,x].sum(),(q['hit'][idx,a]&~q['hit'][idx,x]).sum(),(~q['hit'][idx,a]&q['hit'][idx,x]).sum()])
        v=pd.DataFrame(y,columns='eta edits different excess hits new saved added'.split())
        v.to_csv(out/f'levels_{int(test)}.csv',index=False)
        print(v.to_string(index=False))
