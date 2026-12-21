"""Compute leave-one-recording-out metrics, clustered CIs, replay outcomes and examples."""
from replay import *
import pandas as pd
from sklearn.metrics import average_precision_score
from tools import score_holdout as sh

def paired():
    args=(['runs/benchmark/labels_pred/*.json'],['runs/benchmark/labels_onset/*.json'],3,3)
    new=sh.load([str(OUT/'*.json')],*args)
    old=sh.load(['runs/journal/benchmark_3s/*.json'],*args)
    assert len(new)==len(old)==168 and sum(len(c['y']) for c in new)==20804
    methods=['s_ttc','s_rss','s_thw','s_ncf_decay','prior','s_ttc_qtp','ours']
    for c,v in zip(new,old):
        assert all(c[k]==v[k] for k in ['ego','recording','dataset']) and np.array_equal(c['y'],v['y'])
        c['scores']={**v['scores'],'prior':v['scores']['ours'],**{k:c['scores'][k] for k in methods[-2:]}}
    rng=np.random.default_rng(37)
    rows=[]; macro=[]; curves=[]
    for ds in sh.DATASETS:
        cc=[c for c in new if c['dataset']==ds]
        ids=sorted(set(c['recording'] for c in cc))
        w=rng.multinomial(len(ids),[1/len(ids)]*len(ids),size=5000)
        aucs=[]
        for key in methods:
            pos=[];neg=[]
            for rid in ids:
                sub=[c for c in cc if c['recording']==rid]
                v=np.concatenate([c['scores'][key] for c in sub])
                y=np.concatenate([c['y'] for c in sub]).astype(bool)
                pos.append(v[y]);neg.append(np.sort(v[~y]))
            wins=np.array([[.5*(np.searchsorted(n,p,'left').sum()+np.searchsorted(n,p,'right').sum()) for n in neg] for p in pos])
            denom=(w@list(map(len,pos)))*(w@list(map(len,neg)))
            aucs.append(np.divide(((w@wins)*w).sum(1),denom,out=np.full(5000,np.nan),where=denom>0))
            for budget in [.05,.1,.15,.2]:
                translated=[]
                for i,rid in enumerate(ids):
                    z=np.sort(np.concatenate([n for j,n in enumerate(neg) if i!=j]))
                    bound=z[len(z)-int(budget*len(z))-1]
                    u=z[z>bound]
                    t=(bound+u[0])/2 if len(u) else np.nextafter(bound,np.inf)
                    for c in cc:
                        if c['recording']==rid:
                            translated.append(dict(c,scores={key:c['scores'][key]>=t}))
                r=sh.metrics_one_ds(translated,key,.5,5.)
                r['hits']=round(r['TTW_hit']*r['n_intervals'])
                curves.append(dict(ds=ds,method=key,budget=budget,**r))
                if budget==.1:
                    ap=average_precision_score(np.concatenate([c['y'] for c in cc]),np.concatenate([c['scores'][key] for c in cc]))
                    rows.append(dict(ds=ds,method=key,AUC=sh.auc_of(cc,key),AP=ap,**r))
        macro.append(aucs)
    m=np.mean(macro,0)
    intervals=[]
    for k,x in zip(methods,m):
        for name,v in [(k,x),('ours-'+k,m[-1]-x)]:
            lo,hi=np.nanpercentile(v,[2.5,97.5])
            intervals.append(dict(method=name,lo=lo,hi=hi,valid=np.isfinite(v).sum()))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'warning.csv',index=False)
    pd.DataFrame(intervals).to_csv(ROOT/'warning_ci.csv',index=False)
    pd.DataFrame(curves).to_csv(ROOT/'transfer.csv',index=False)
    print(df.groupby('method')[['AUC','AP','TPR','FPR','TTW','TDCR']].mean().join(df.groupby('method').hits.sum()))

def decision():
    rows=[];select=[]
    for path in sorted(OUT.glob('*.json')):
        for c in json.loads(path.read_text())['cases']:
            ds=c['dataset']
            for r in c['rows']:
                pair=np.array(r['pair'])
                sat=np.array(r['sat']) if r['complete'] else None
                q=choose(pair)
                i=r['selected']
                meta=dict(ds=ds,r=c['recording'],e=c['ego'],f=r['frame'],complete=r['complete'])
                gain=r['ours']-q['risk'][:,i].max()
                select.append(dict(**meta,a=i,keep=r['ours'],gain=gain,transfer=q['transfer'][i],
                                   feasible=q['feasible'].any(),size=q['feasible'].sum(),
                                   changed=i!=r['unguarded'],**{f'R{d}{a}':q['risk'][d,a] for d in range(2) for a in range(4)}))
                for name,act in [('keep',0),('hard',3)]+[(k,r[k]) for k in ('nominal','minimax','unguarded','selected')]:
                    z=dict(**meta,method=name,index=act,brake=int(act>0),a=ACTIONS[act],
                           risk=q['risk'][:,act].max(),exceeds=q['risk'][:,act].max()>.05,
                           harm=q['transfer'][act],viol=q['transfer'][act]>.0200001)
                    if sat is not None:
                        hit=sat[:,act].any(1)
                        base=sat[0,0].any()
                        z.update(early=int(hit[0]),late=int(hit[1]),either=int(hit.any()),
                                 saved=int(base and not hit.any()),induced=int(not base and hit.any()),
                                 new_actor=int((sat[:,act]>sat[:,:1].squeeze(1)).any()))
                    rows.append(z)
    df=pd.DataFrame(rows)
    d=pd.DataFrame(select)
    d.to_csv(ROOT/'windows.csv',index=False)
    print(d.groupby('ds').agg({'complete':['sum','size'],'changed':'sum','feasible':'mean','size':'mean'}))
    print(d.a.value_counts())
    data=[]
    for ds in list(sh.DATASETS)+['All']:
        z=df if ds=='All' else df[df.ds==ds]
        for method,v in z.groupby('method'):
            data.append(dict(ds=ds,method=method,n=len(v),complete=v.complete.sum(),
                             **v[['brake','a','risk','exceeds','harm','viol']].mean().to_dict(),
                             **v[['early','late','either','saved','induced','new_actor']].sum().to_dict()))
    s=pd.DataFrame(data);s.to_csv(ROOT/'decision.csv',index=False)
    print(s[s.ds=='All'].to_string(index=False))
    c=df[df.complete].groupby(['ds','r','method'])[['early','late','either','saved','induced','new_actor']].sum()
    c['n']=df[df.complete].groupby(['ds','r','method']).size()
    c.to_csv(ROOT/'counts.csv')
    rng=np.random.default_rng(37)
    stats=[]
    for ref in ['keep','hard','nominal','minimax','unguarded']:
        for metric in ['either','new_actor']:
            a=c.xs('selected',level='method')
            b=c.xs(ref,level='method')
            num=den=0
            for ds in sh.DATASETS:
                g=(a[metric]-b[metric]).loc[ds]
                w=rng.multinomial(len(g),[1/len(g)]*len(g),5000)
                num=num+w@g.values
                den=den+w@a.n.loc[ds].values
            lo,hi=np.percentile(num/den,[2.5,97.5])
            stats.append(dict(ref=ref,metric=metric,delta=(a[metric]-b[metric]).sum()/a.n.sum(),lo=lo,hi=hi))
    pd.DataFrame(stats).to_csv(ROOT/'decision_ci.csv',index=False)
if __name__=='__main__':paired();decision()
