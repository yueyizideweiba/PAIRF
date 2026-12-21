"""rounD sensitivity: recompute all actions and all dense contacts along a shared circular arc."""
from replay import *
import pandas as pd

def turn(history,f):
    if f-10 not in history:return 0.
    s,p=history[f],history[f-10]
    v,w=np.linalg.norm(s.velocity),np.linalg.norm(p.velocity)
    if min(v,w)<1.:return 0.
    angle=np.angle(np.exp(1j*(s.yaw-p.yaw)))
    limit=min(.2,4/v**2)
    return np.clip(angle/(.2*(v+w)),-limit,limit)

def replay_one(path,net,cal):
    cases=json.loads(path.read_text())['cases']
    ds,rid=cases[0]['dataset'],cases[0]['recording']
    items=[(c['ego'],r) for c in cases for r in c['rows'] if r['complete']]
    if not items:return []
    tr,cur=J.read(ds,rid,{r['frame']+k for e,r in items for k in (0,20,40,60,75)})
    pred=J.predict(net,ds,tr,cur,sorted({(r['frame'],i) for e,r in items for i in r['ids']}),cal)
    rows=[];parts=[];kappa=[]
    for e,r in items:
        f=r['frame']
        if not all(k in tr[i] for k in range(f+1,f+76) for i in r['ids']):continue
        rows.append((e,r,turn(tr[e],f)))
        for i in r['ids']:
            future=[(*tr[i][k].position,tr[i][k].yaw) for k in range(f+1,f+76)]
            parts.append((cur[f][e],cur[f][i],pred[f,i],future))
            kappa.append(rows[-1][-1])
    scores=[];truth=[]
    for j in range(0,len(parts),256):
        batch=parts[j:j+256];k=kappa[j:j+256]
        scores.extend(x for x,_ in evaluate([(e,i,p,z[4::5]) for e,i,p,z in batch],k))
        es,os,_,future=zip(*batch)
        truth.extend(sat_margin(es,os,future,np.arange(1,76)/25,k))
    it=iter(zip(scores,truth));result=[]
    for e,r,k in rows:
        x,m=[np.stack(v,-1) for v in zip(*[next(it) for _ in r['ids']])]
        sat=m<=0
        policy=choose(x)
        if k==0:assert np.max(abs(r['pair']-x))<1e-4
        for key,a in [('keep',0),('selected',policy['selected']),('unguarded',policy['unguarded'])]:
            result.append((rid,e,r['frame'],k,key,a,sat[:,a].any(),(sat[:,a]>sat[:,0]).any()))
    print(path,len(rows),flush=True)
    return result

if __name__=='__main__':
    net=J.PredictorQTP(str(ROOT/'full_37.pt'))
    net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    rows=[v for path in sorted(OUT.glob('rounD_*.json')) for v in replay_one(path,net,cal)]
    df=pd.DataFrame(rows,columns='r e f curvature method a either new_actor'.split())
    base=pd.read_csv(ROOT/'dense.csv.gz').query('ds=="rounD"')
    m=df.merge(base,on=['r','e','f','method'],validate='one_to_one',suffixes=('','_line'))
    assert len(m)==len(df)==3*sum(base.method=='keep')
    m['changed']=m.a!=m.a_line
    stats=m.groupby(['r','method']).agg(n=('a','size'),changed=('changed','sum'),either=('either','sum'),
        either_line=('either_line','sum'),new_actor=('new_actor','sum'),new_actor_line=('new_actor_line','sum'))
    stats.to_csv(ROOT/'curvature.csv')
    print(stats.groupby('method').sum().to_string())
