"""Verify complete future tracks on the full 25 Hz grid without changing decisions."""
from replay import *
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

def check(path):
    cases=json.loads(path.read_text())['cases']
    ds,rid=cases[0]['dataset'],cases[0]['recording']
    fs=[r['frame'] for c in cases for r in c['rows'] if r['complete']]
    if not fs:return []
    tr,cur=J.read(ds,rid,{k for f in fs for k in (f,f+20,f+40,f+60,f+75)})
    parts=[]; rows=[]
    for c in cases:
        e=c['ego']
        for r in c['rows']:
            if not r['complete']:continue
            f=r['frame']
            if not all(k in tr[i] for k in range(f+1,f+76) for i in r['ids']):continue
            rows.append((e,r))
            for i in r['ids']:
                future=[(*tr[i][k].position,tr[i][k].yaw) for k in range(f+1,f+76)]
                parts.append((cur[f][e],cur[f][i],future))
    it=iter(np.concatenate([sat_margin(*zip(*parts[j:j+256]),np.arange(1,76)/25) for j in range(0,len(parts),256)]))
    result=[]
    for e,r in rows:
        m=np.stack([next(it) for i in r['ids']],-1)
        sat=m<=0
        assert (sat>=np.array(r['sat'])).all()
        x=np.array(r['pair'])
        vals={k:r[k] for k in ['selected','nominal','minimax','unguarded']}
        vals['keep']=0
        for tau in (0,.005,.01,.02,.05,.1,.2,.5,1):
            vals[f'tau{tau}']=choose(x,transfer=tau)['selected']
        for key,i in vals.items():
            hit=sat[:,i].any()
            base=sat[0,0].any()
            result.append((ds,rid,e,r['frame'],cur[r['frame']][e].cls,key,i,hit,base and not hit,
                           hit and not base,(sat[:,i]>sat[:,0]).any(),sat[0,i].any(),sat[1,i].any()))
    print(path,len(result),flush=True)
    return result
if __name__=='__main__':
    if '--coherent' in sys.argv:
        OUT=ROOT.parent/'paper/cache/coherent'
        ROOT=ROOT.parent/'paper/study'
    with ProcessPoolExecutor(5) as pool:
        rows=[v for lst in pool.map(check,sorted(OUT.glob('*.json'))) for v in lst]
    df=pd.DataFrame(rows,columns='ds r e f cls method a either saved induced new_actor early late'.split())
    df.to_csv(ROOT/'dense.csv.gz',index=False)
    print(df[df.method=='selected'].cls.value_counts())
    print(df.groupby('method')[['either','saved','induced','new_actor','early','late']].sum())
    s=df.groupby(['ds','r','method'])[['either','new_actor']].sum()
    s['n']=df.groupby(['ds','r','method']).size()
    stats=[]
    for ref in ['keep','nominal','minimax','unguarded']:
        for key in ('either','new_actor'):
            rng=np.random.default_rng(37)
            a=s.xs('selected',level='method')
            b=s.xs(ref,level='method')
            diff=a[key]-b[key]
            num=den=0
            for ds in J.SH.DATASETS:
                g=diff.loc[ds]
                w=rng.multinomial(len(g),[1/len(g)]*len(g),5000)
                num=num+w@g.values
                den=den+w@a.n.loc[ds].values
            lo,hi=np.percentile(num/den,[2.5,97.5])
            stats.append(dict(ref=ref,metric=key,delta=diff.sum()/a.n.sum(),lo=lo,hi=hi))
    pd.DataFrame(stats).to_csv(ROOT/'dense_ci.csv',index=False)
