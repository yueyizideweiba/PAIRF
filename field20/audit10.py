"""Paired, episode-level outcomes. Split joint first contacts, never concatenate matched awareness strata."""
from pathlib import Path
from analysis5 import dif
import numpy as np,pandas as pd,json,gzip,itertools
here=Path(__file__).resolve().parent
study=here/'study';N=study/'nine'
def sim():
    d={}
    for p in sorted(N.glob('*_*_*_*_*.csv')):
        split,k,seed,n,m=p.stem.split('_')
        f=pd.read_csv(p)
        assert len(f)==int(n) and np.array_equal(f.case,np.arange(int(n))) and (f.hit==(f.ego|f.bg)).all()
        assert f.policy.eq(m).all() and f.kind.eq(k).all()
        label=split+'_'+k if k in ('occluded','aware') else split
        f=f.set_index(['kind','case'])
        d.setdefault(label,{}).setdefault(m,[]).append(f)
    summary=[];contrasts=[];transfers=[]
    ref=pd.read_csv(study/'transfer5.csv.gz')
    for label,table in sorted(d.items()):
        a={m:pd.concat(t).sort_index() for m,t in table.items()}
        f=a['protect']
        for m,t in a.items():
            if not t.index.equals(f.index):continue
            summary.append([label,m,len(t),*map(int,[t.hit.sum(),t.ego.sum(),t.bg.sum(),(t.bg&t.ego).sum(),t.success.sum(),t.changed.gt(0).sum(),t.steer.sum()]),t.rear_brake.mean(),t.strong.mean()])
            if label=='primary':
                g=ref[ref.test.eq('all5')].set_index(['kind','case']).sort_index()
                assert g.index.equals(t.index)
                for l in ('free','other','ego'):
                    w=t[g.hold==l]
                    transfers.append([l,m,len(w),w.hit.sum(),w.ego.sum(),w.bg.sum(),w.success.sum()])
            for col in ('hit','ego','bg','success'):
                contrasts.append([label,m,col,int(t[col].sum()),int(f[col].sum()),*dif(t[col],f[col])])
    summary=pd.DataFrame(summary,columns='group strategy N any ego neighbors both success switch steer speed_loss hard_s'.split())
    summary.to_csv(N/'summary.csv',index=False)
    cd=pd.DataFrame(contrasts,columns='group reference event before after avoided added delta_pp low high p'.split())
    cd.to_csv(N/'paired.csv',index=False)
    pd.DataFrame(transfers,columns='hold policy n hit ego bg success'.split()).to_csv(N/'strata.csv',index=False)
    print(summary[summary.strategy.isin(['solo','mean','protect','independent','ego9','removed'])].iloc[:,:9].to_string(index=False))
def road():
    with gzip.open(N/'trials.jsonl.gz','rt') as f:data=pd.DataFrame(json.loads(l) for l in f)
    df=pd.concat([pd.read_csv(N/('screen_%d.csv'%s)) for s in (672,888)]).set_index('j')
    n=df.included.sum()
    assert len(df)==960 and df.scenario.nunique()==960 and n==108
    assert data.groupby(['j','bg','method']).size().eq(1).all()
    assert data.groupby(['bg','method']).size().eq(n).all()
    v=df.loc[data.j]
    assert v.included.all() and np.all(v.scenario.to_numpy()==data.scenario.to_numpy()) and np.all(v.ego.to_numpy()==data.ego.to_numpy())
    assert data.groupby('j').hit.count().isin([0,len(data)//n]).all()
    active=data.dropna(subset='hit').copy()
    w=active.method.isin(['protect','mean','solo','flow','full','removed','direct9'])
    assert active[w].checks.eq(active[w].steps).all()
    active['events_n']=active.events.map(len)
    cols=['hit','road','goal','events_n','delta','changed','steps','checks']
    table=active.groupby(['bg','method'])[cols].agg('sum').astype(int)
    table['N']=active.groupby(['bg','method']).size()
    table.to_csv(N/'public.csv')
    compare=[]
    for (bg,j),q in active.groupby(['bg','j']):
        a=q.set_index('method')
        for name,row in a.iterrows():
            f=a.loc['protect'];end=min(row.steps,f.steps)
            pairs=lambda x:set(i for i,t in x.events.items() if t<=end)
            s,t=pairs(row),pairs(f)
            compare.append([bg,j,name,end,len(s),len(t),len(s-t),len(t-s),int(row.hit>f.hit),int(row.hit<f.hit)])
    pd.DataFrame(compare,columns='bg j reference steps base final gone added ego_avoided ego_added'.split()).to_csv(N/'public_pairs.csv',index=False)
    print(table)
if __name__=='__main__':
 sim()
 if (N/'trials.jsonl.gz').exists():road()
