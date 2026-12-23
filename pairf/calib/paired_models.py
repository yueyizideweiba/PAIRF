"""Match alarm outcomes by recording, frame, ego ID and target ID before any comparison."""
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import average_precision_score
here=Path(__file__).resolve().parent
modes=['map37','single37','history37','current_axis37','axis37','axis41','axis53']
split=['main','site','extra']
z=None
for mode in modes:
    d=here if mode=='map37' else here/mode
    v=pd.concat([pd.read_csv(d/f'{s}.csv.gz',float_precision='round_trip') for s in split],ignore_index=True)
    cols=['dataset','r','f','e','o','truth','part']
    if z is None:z=v[cols].copy()
    assert v[cols].equals(z[cols])
    for suffix,score in [('W0',v.w0),('F',(v.w0+v.w30)/2),('W30',v.w30)]:
        assert not score.eq(.05).any()
        z[mode+'_'+suffix]=score
truth=z.truth<=0
rng=np.random.default_rng(2637)
values=[];pairs=[]
for part in split+['test']:
    g=z if part=='test' else z[z.part==part]
    labels=truth[g.index]
    pred=g[[s for s in z if s.startswith(tuple(modes))]]
    alarm=pred>.05
    for k,a in alarm.items():
        values.append(dict(part=part,method=k,n=len(g),positive=labels.sum(),alerts=a.sum(),misses=(labels&~a).sum(),
                           false_alarms=((~labels)&a).sum(),ap=average_precision_score(labels,pred[k])))
    clusters=g.groupby(['dataset','r']).ngroup()
    nrec=clusters.nunique()
    order=rng.integers(nrec,size=(20000,nrec))
    for a,b in [('map37_F',k+'_F') for k in modes[1:]]+[(k+'_W0',k+'_F') for k in modes]+[(k+'_W30',k+'_F') for k in modes]+[(m+'_F','axis37_F') for m in ('axis41','axis53')]+[('history37_F','axis37_F'),('current_axis37_F','axis37_F')]:
        for what,mask in [('misses',labels),('false_alarms',~labels)]:
            ea=(labels!=alarm[a])&mask;eb=(labels!=alarm[b])&mask
            diff=(eb.astype(int)-ea.astype(int)).groupby(clusters).sum().values
            count=mask.groupby(clusters).sum().values
            denom=count[order].sum(1)
            ok=denom>0
            d=100*diff[order].sum(1)[ok]/denom[ok]
            lo,hi=np.quantile(d,[.025,.975])
            pairs.append(dict(part=part,before=a,after=b,outcome=what,eligible=mask.sum(),count_ref=ea.sum(),count_alt=eb.sum(),
                              removed=(ea&~eb).sum(),added=(eb&~ea).sum(),delta_pp=100*diff.sum()/count.sum(),
                              lo=lo,hi=hi,replicates=ok.sum(),n_recordings=nrec))
v=pd.DataFrame(values);p=pd.DataFrame(pairs)
v.to_csv(here/'scores.csv',index=False)
p.to_csv(here/'model_pairs.csv',index=False)
print(v[v.part=='test'].round(5).to_string(index=False))
print(p[(p.before=='map37_F')&(p.after=='axis37_F')].round(5).to_string(index=False))
