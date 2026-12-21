"""Temporal quadrature stress test using recorded origins only."""
from paired_study import files, tmp, here
from experiments.solver.comparison import scores
from comparison_stats import bootstrap_ids, ranks
import numpy as np
import pandas as pd
import pickle


def run():
    study=here/'study'
    rows=[]
    for p in files():
        ds,rid,frames=pickle.loads((tmp/p.stem).read_bytes())
        pairs=[q for e,r,pp in frames for q in pp]
        pieces=[]
        for j in range(0,len(pairs),384):
            args=list(zip(*pairs[j:j+384]))[:3]
            pieces.append(scores(*args,'conditional',hold=True,time_order=96)[:,0,0])
        it=iter(np.concatenate(pieces))
        for e,r,pp in frames:
            rows.append((ds,rid,e,r['frame'],1-np.prod([1-next(it) for q in pp])))
        print(ds,rid,flush=True)
    keys=['ds','r','e','f']
    x=pd.DataFrame(rows,columns=keys+['glr96'])
    d=pd.read_csv(study/'benchmark.csv.gz',float_precision='round_trip')
    d=d.merge(x,on=keys,validate='one_to_one')
    assert len(d)==13125
    x.to_csv(study/'glr96.csv.gz',index=False)
    ids=d.groupby(['ds','r']).size()
    w=np.vstack([np.ones(len(ids),int),bootstrap_ids(ids)])
    idx=d.groupby(['ds','r']).ngroup().values
    vals=ranks(d.label.values,d.glr96.values,idx,w)
    dif=ranks(d.label.values,d.path0.values,idx,w)-vals
    report=[[key,vals[0,j],dif[0,j],*np.nanpercentile(dif[1:,j],[2.5,97.5])]
            for j,key in enumerate(('ap','auc'))]
    out=pd.DataFrame(report,columns='metric glr96 delta lo hi'.split())
    out.to_csv(study/'time_check.csv',index=False)
    print(out)

if __name__=='__main__':
    run()
