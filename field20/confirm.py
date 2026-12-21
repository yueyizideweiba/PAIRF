from recheck import *
from decision import select
from triad_query import evaluate
d=pd.read_csv(out/'actions.csv.gz')
v=d[d.fulla!=d['e0.02a']]
log=[]
for (ds,r),data in v.groupby(['ds','r']):
    ds,r,rows=pickle.loads(((site if data.site.iloc[0] else tmp)/f'{ds}_{r}').read_bytes())
    rows=[(e,t,p) for e,t,p in rows if (e,t['frame']) in set(zip(data.e,data.f))]
    missing,_=vet(ds,r,rows)
    for e,entry,p in rows:
        act=data.query("e==@e and f==@entry['frame']".replace("@entry['frame']",str(entry['frame']))).iloc[0]
        for n in [128,512,1024]:
            pred=evaluate(p[0][0],{o.track_id:fix(o,missing) for _,o,*_ in p},{o.track_id:q for _,o,q,*_ in p},surface(ds,r),samples=n)
            base,a=pred['baseline'],pred['action']
            if n==128:assert base==act.fulla and a==act['e0.02a']
            log.append([ds,r,e,entry['frame'],n,act.fulla,act['e0.02a'],base,a,pred['worst'][base],pred['max_transfer'][base]])
d=pd.DataFrame(log,columns='ds r e f M old0 old1 new0 new1 W H'.split())
d.to_csv(out/'rerun.csv',index=False)
for n,q in d.groupby('M'):print(n,len(q),(q.old0==q.new0).sum(),(q.old1==q.new1).sum(),(q.new0!=q.new1).sum())
print(d[d.e==556].tail(6))
