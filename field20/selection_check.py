"""Post-hoc comparison of preference for low actuation vs low model score."""
from analysis_triad import *
from decision import select
def compare_preferences(test):
    z,q,_=collect(test)
    ix=q['road'][:,0]
    w,h,road=[q[k][ix] for k in ('w','h','road')]
    stage,ref,tier=select(w,h,road)
    j=np.arange(len(ref))
    result=[]
    for name,allowed in [('effort',None),('score_first_tier',road&((stage[:,None]!=1)|comfort)),('score_all',road)]:
        if allowed is None:
            a=ref
        else:
            best=order[np.where(allowed,w,np.inf)[:,order].argmin(1)]
            a=np.where(np.isin(stage,[1,2]),best,ref)
            assert (w[j,a]<=w[j,ref]).all()
        t=z.loc[ix,keys].copy()
        t['site']=test;t['stage']=stage;t['policy']=name;t['a']=a;t['change']=a!=ref
        t['w']=w[j,a];t['strength']=B[a]**2+L[a]**2;t['emergency']=~comfort[a]
        t['hit']=q['hit'][ix][j,a];t['new']=q['new'][ix][j,a]
        t['improve']=q['hit'][ix][j,ref]&~t.hit;t['worse']=~q['hit'][ix][j,ref]&t.hit
        result.append(t)
    return pd.concat(result)
if __name__=='__main__':
    d=pd.concat([compare_preferences(k) for k in [False,True]],ignore_index=True)
    d.to_csv(out/'preference.csv.gz',index=False)
    print(d.query('stage in [1,2]').groupby(['site','policy']).agg(n=('hit','size'),change=('change','sum'),w=('w','mean'),s=('strength','mean'),hard=('emergency','sum'),contact=('hit','sum'),new=('new','sum'),saved=('improve','sum'),lost=('worse','sum')).to_string())
