from cases import *
import statistics_report as st
if __name__=='__main__':
    st.OUT=cache/'coherent'
    st.ROOT=here/'study'
    assert len(list(st.OUT.glob('*.json')))==46
    st.paired()
    st.decision()
    x=pd.read_csv(st.ROOT/'windows.csv')
    y=pd.read_csv(ROOT/'windows.csv')
    q=x.merge(y,on=['ds','r','e','f','complete'],validate='one_to_one',suffixes=('','_old'))
    assert len(q)==20804
    print(q.feasible.sum(),(q.a!=q.a_old).sum())
    d=pd.read_csv(st.ROOT/'dense.csv.gz')
    z=q.merge(d.query('method=="keep"')[['ds','r','e','f','either']],on=['ds','r','e','f'],validate='one_to_one')
    assert len(z)==13125
    for key in ['keep','keep_old']:
        p=z[key];g=z.either
        print(key,p.mean(),g.mean(),((p-g)**2).mean(),(p>.95).sum())
        r=z.groupby(pd.cut(p,[-1,.01,.05,.2,.5,.95,1]),observed=True).agg(n=('either','size'),mean_score=(key,'mean'),observed=('either','mean'))
        r.to_csv(st.ROOT/('score_replay'+key[4:]+'.csv'))
    print(d[d.method=='unguarded'].query('new_actor').groupby(['ds','r','e']).size())
    print(d[d.method=='selected'].query('new_actor').groupby(['ds','r','e']).size())
