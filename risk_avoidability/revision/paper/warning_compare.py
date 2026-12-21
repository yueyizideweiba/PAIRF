"""Compare the same scores against recorded conflict proxies, including incomplete futures."""
import json
import numpy as np
import pandas as pd
from paired_study import files, J, ROOT, here, cache
from statistics_report import sh
from comparison_stats import ranks
from experiments.solver.comparison import scores
from experiments.solver.path_contact import inputs, quadrature

out=here/'study'
keys=['ds','r','e','f']
methods=['s_ttc','s_ttc_qtp','block','ru','conditional','ours']


def additional(net,cal,path):
    cs=json.loads(path.read_text())['cases']
    ds,rid=cs[0]['dataset'],cs[0]['recording']
    rows=[(c['ego'],r) for c in cs for r in c['rows'] if not r['complete']]
    if not rows:
        return []
    tr,cur=J.read(ds,rid,{r['frame'] for e,r in rows})
    pred=J.predict(net,ds,tr,cur,sorted({(r['frame'],i) for e,r in rows for i in r['ids']}),cal)
    parts=[(cur[f][e],cur[f][i],pred[f,i]) for e,r in rows for f in [r['frame']] for i in r['ids']]
    values=[]
    for j in range(0,len(parts),256):
        argv=list(zip(*parts[j:j+256]))
        s,_=inputs(*argv)
        q=quadrature(s[:,:1],[[0,0]])[:,0,0].clip(0,1)
        values.extend(zip(q,*[scores(*argv,k,hold=True)[:,0,0] for k in ('ru','conditional')]))
    it=iter(values)
    results=[]
    for e,r in rows:
        a,b,c=np.array([next(it) for i in r['ids']]).T
        np.testing.assert_allclose(a,np.array(r['pair'])[0,0],atol=2e-5)
        results.append((ds,rid,e,r['frame'],b.max(),1-(1-c).prod()))
    print(ds,rid,len(rows),flush=True)
    return results


def load_scores():
    net=J.PredictorQTP(str(ROOT/'full_37.pt'))
    net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    partial=[row for path in files() for row in additional(net,cal,path)]
    b=pd.read_csv(out/'benchmark.csv.gz',float_precision='round_trip')
    cols=['ru','conditional']
    d=pd.concat([b[keys+['ru0','conditional0']].set_axis(keys+cols,axis=1),
                 pd.DataFrame(partial,columns=keys+cols)]).set_index(keys)
    assert len(d)==20804 and d.index.is_unique
    args=(['runs/benchmark/labels_pred/*.json'],['runs/benchmark/labels_onset/*.json'],3,3)
    new=sh.load([str(cache/'coherent/*.json')],*args)
    old=sh.load(['runs/journal/benchmark_3s/*.json'],*args)
    raw=[c for path in files() for c in json.loads(path.read_text())['cases']]
    assert len(raw)==len(new)==len(old)==168
    frames=[]
    for c,n,z in zip(raw,new,old):
        assert all(c[k]==n[k]==z[k] for k in ('dataset','recording','ego'))
        assert len(c['rows'])==len(n['y']) and np.array_equal(n['y'],z['y'])
        a=pd.DataFrame(dict(ds=c['dataset'],r=c['recording'],e=c['ego'],f=[r['frame'] for r in c['rows']],
                            label=n['y'],onset=n['y_onset'],s_ttc=z['scores']['s_ttc'],prior=z['scores']['ours'],
                            ours=n['scores']['ours'],s_ttc_qtp=n['scores']['s_ttc_qtp']))
        frames.append(a)
    allrows=pd.concat(frames).join(d,on=keys,validate='one_to_one')
    assert not allrows[cols].isna().any().any()
    allrows.to_csv(out/'proxy.csv.gz',index=False)


def evaluate():
    x=pd.read_csv(out/'proxy.csv.gz',float_precision='round_trip')
    block=pd.DataFrame([(c['dataset'],c['recording'],c['ego'],r['frame'],r['ours'])
                        for p in sorted((ROOT/'replay').glob('*.json'))
                        for c in json.loads(p.read_text())['cases'] for r in c['rows']],columns=keys+['block'])
    x=x.drop(columns='block',errors='ignore').merge(block,on=keys,validate='one_to_one')
    assert len(x)==20804
    x.to_csv(out/'proxy.csv.gz',index=False)
    result=[]
    rng=np.random.default_rng(37)
    for ds in sh.DATASETS:
        z=x[x.ds==ds]
        ind=z.groupby('r').ngroup().values
        n=z.r.nunique()
        w=np.vstack([np.ones(n,int),rng.multinomial(n,[1/n]*n,5000)])
        result.append([ranks(z.label.values,z[m].values,ind,w) for m in methods])
    s=np.mean(result,axis=0)
    rows=[]
    for i,m in enumerate(methods):
        for j,name in enumerate(('ap','auc')):
            v=s[i,:,j]
            delta=s[-1,:,j]-v
            rows.append([m,name,v[0],*np.nanpercentile(v[1:],[2.5,97.5]),delta[0],
                         *np.nanpercentile(delta[1:],[2.5,97.5]),np.isfinite(delta[1:]).sum()])
    r=pd.DataFrame(rows,columns='method metric value lo hi delta delta_lo delta_hi valid'.split())
    r.to_csv(out/'proxy_stats.csv',index=False)
    print(r.round(5).to_string(index=False))
    prev=pd.read_csv(out/'warning.csv').groupby('method')[['AP','AUC']].mean()
    prev.loc['block']=pd.read_csv(ROOT/'warning.csv').query('method=="ours"')[['AP','AUC']].mean()
    for m in set(prev.index)&set(methods):
        np.testing.assert_allclose(prev.loc[m],r.loc[r.method==m,'value'])

if __name__=='__main__':
    load_scores()
    evaluate()
