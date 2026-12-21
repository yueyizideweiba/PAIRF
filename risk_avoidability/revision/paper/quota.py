"""Paired diagnostic with identical recording-level brake amplitude histograms.
Solve a transportation LP on predicted scores only, then evaluate the selected actions.
"""
from cases import *
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
def solve(path):
    cs=json.loads(path.read_text())['cases']
    ds,rid=cs[0]['dataset'],cs[0]['recording']
    rows=[(c['ego'],r) for c in cs for r in c['rows'] if r['complete']]
    if not rows:return []
    tr,cur=J.read(ds,rid,{r['frame']+k for e,r in rows for k in (0,20,40,60,75)})
    rows=[(e,r) for e,r in rows if all(k in tr[i] for k in range(r['frame']+1,r['frame']+76) for i in r['ids'])]
    if not rows:return []
    F=np.array([choose(r['pair'])['risk'].max(0) for e,r in rows])
    a=np.array([r['selected'] for e,r in rows])
    b=np.zeros_like(a)
    slots=np.sort(a[a>0])
    x,j=linear_sum_assignment((F[:,slots]-F[:,0:1]).T)
    b[j]=slots[x]
    assert Counter(a)==Counter(b) and F[np.arange(len(b)),b].sum()<=F[np.arange(len(a)),a].sum()+1e-6
    parts=[]
    for e,r in rows:
        f=r['frame']
        for i in r['ids']:
            future=[(*tr[i][k].position,tr[i][k].yaw) for k in range(f+1,f+76)]
            parts.append((cur[f][e],cur[f][i],future))
    it=iter(np.concatenate([sat_margin(*zip(*parts[j:j+256]),np.arange(1,76)/25) for j in range(0,len(parts),256)]))
    rs=[]
    for n,(e,r) in enumerate(rows):
        sat=np.stack([next(it) for i in r['ids']],-1)<=0
        for key,idx in [('guard',a[n]),('quota',b[n])]:
            hit=sat[:,idx].any()
            base=sat[0,0].any()
            rs.append((ds,rid,e,r['frame'],key,idx,F[n,idx],hit,base and not hit,hit and not base,(sat[:,idx]>sat[:,0]).any(),sat[0,idx].any(),sat[1,idx].any()))
    print(ds,rid,len(rows),flush=True)
    return rs

if __name__=='__main__':
    OUT=cache/'coherent'
    with ProcessPoolExecutor(5) as pool:
        rows=[v for lst in pool.map(solve,sorted(OUT.glob('*.json'))) for v in lst]
    df=pd.DataFrame(rows,columns='ds r e f rule a W either saved induced new_actor early late'.split())
    df.to_csv(cache/'quota.csv.gz',index=False)
    assert len(df)==26250
    print(df.groupby('rule')[['either','saved','induced','new_actor','early','late']].sum())
    print(df.groupby('rule').W.mean(),pd.crosstab(df.rule,df.a))
    df['brake']=df.a>0
    s=df.groupby(['ds','r','rule'])[['either','new_actor','brake','saved','induced','early','late','W']].sum()
    s['n']=df.groupby(['ds','r','rule']).size()
    s.to_csv(here/'study/quota.csv')
    ci=[]
    for key in ('either','new_actor'):
        rng=np.random.default_rng(37)
        a=s.xs('guard',level='rule')
        b=s.xs('quota',level='rule')
        diff=a[key]-b[key]
        num=den=0
        for ds in J.SH.DATASETS:
            g=diff.loc[ds]
            w=rng.multinomial(len(g),[1/len(g)]*len(g),5000)
            num=num+w@g.values
            den=den+w@a.n.loc[ds].values
        lo,hi=np.percentile(num/den,[2.5,97.5])
        ci.append(dict(metric=key,delta=diff.sum()/a.n.sum(),lo=lo,hi=hi))
    print(ci)
    pd.DataFrame(ci).to_csv(here/'study/quota_ci.csv',index=False)
