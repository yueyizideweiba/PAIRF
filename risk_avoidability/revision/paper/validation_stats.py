"""Join by recording/frame/ego. Bootstrap recordings on the old set and sites on the new set."""
from comparison_stats import ranks,bootstrap_ids,study
from sklearn.metrics import average_precision_score as ap
import numpy as np,pandas as pd
K=['ds','r','e','f']
def merge(u,v):
    x=u.merge(v,on=K,validate='1:1')
    assert len(x)==len(u)==len(v)
    return x
def run():
    metrics=[]
    def record(group,measure,d):
        y=d['path']
        for name,x in d.items():
            delta=y-x
            metrics.append([group,measure,name,x[0],*np.nanquantile(x[1:],[.025,.975]),delta[0],*np.nanquantile(delta[1:],[.025,.975]),np.isfinite(x[1:]).sum()])
    gs=pd.read_csv(study/'gssm.csv.gz',float_precision='round_trip')
    for split in ['original','heldout']:
        if split=='original':
            d=pd.read_csv(study/'benchmark.csv.gz',float_precision='round_trip').rename(columns=lambda k:k.removesuffix('0'))
            g=merge(merge(pd.read_csv(study/'spatial.csv'),pd.read_csv(study/'drift.csv')),pd.read_csv(study/'gssm_grid.csv'))
            groups=['ds','r']
        else:
            d=pd.read_csv(study/'heldout.csv',float_precision='round_trip')
            groups=['ds','loc']
        d=merge(d,gs.query('split==@split'))
        ids=d.groupby(groups).size()
        ind=d.groupby(groups).ngroup().values
        w=np.vstack([np.ones(len(ids),int),bootstrap_ids(ids)])
        y=d.label.values
        scores=['path','ru','conditional',*gs.columns[-4:]]
        vals={}
        for m in scores:
            vals[m]=ranks(y,d[m].values,ind,w)
            np.testing.assert_allclose(vals[m][0,0],ap(y,d[m]))
        for k,metric in enumerate(['ap','auc']):record(split,metric,{m:p[:,k] for m,p in vals.items()})
        if split=='original':
            for metric in ['ap','recall']:
                vals={}
                for m in ['gssm','drift','path','peak','ru','conditional']:
                    b=g.groupby(groups)[m+'_'+metric].mean().reindex(ids.index)
                    assert b.notna().sum()==46 and g[m+'_'+metric].count()==209
                    vals[m]=(w@b.fillna(0).values)/(w@b.notna().astype(int).values)
                record('grid',metric,vals)
            g.groupby(groups).mean(numeric_only=True).groupby(level=0).mean().to_csv(study/'grid_by_domain.csv')
        else:
            rows=[]
            for key,b in d.groupby(groups):
                rows.append([*key,len(b),b.label.sum(),*[ap(b.label,b[m]) if b.label.sum() else np.nan for m in scores],
                    *[b[c].sum() for c in ['unguarded_hit','unguarded_new','selected_hit','selected_new']],
                    (b.selected>0).sum(),(b.unguarded>0).sum()])
            pd.DataFrame(rows,columns=groups+['size','positive']+scores+['scene','scene_new','guard','guard_new','brakes','unbrakes']).to_csv(study/'by_site.csv',index=False)
    tab=pd.DataFrame(metrics,columns='split metric method val lo hi diff dlo dhi valid'.split())
    tab.to_csv(study/'validation.csv',index=False)
    print(tab.query("metric!='auc'").round(4).to_string(index=False))
if __name__=='__main__':run()
