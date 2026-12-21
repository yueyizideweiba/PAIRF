"""Recording-cluster bootstrap for matched score functions. No resampling of pixels."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

study = Path(__file__).parent/'study'
methods = ('ru','ru5','fixed','conditional','centers','peak','path')
keys = ['ds','r']
labels = dict(ru='Ru-Prob',ru5='Ru-Prob (5 Hz)',fixed='GLR-12',conditional='GLR-C',centers='候选中心',peak='逐时峰值',
              path='PAIRF',guard='逐车约束')


def bootstrap_ids(ids,B=5000):
    rng = np.random.default_rng(37)
    return np.column_stack([rng.multinomial(n,[1/n]*n,B) for n in ids.groupby(level=0).size()])


def ranks(y,p,index,w):
    """Weighted empirical AP and AUC. Include an entire group at tied scores."""
    order = np.argsort(-p,kind='stable')
    yp = y[order].astype(bool)
    pos = np.flatnonzero(yp)
    score = -p[order]
    left = np.searchsorted(score,score[pos])
    right = np.searchsorted(score,score[pos],'right')
    ans = []
    for j in range(0,len(w),96):
        weight = w[j:j+96,index[order]]
        c = np.pad(weight.cumsum(1),((0,0),(1,0)))
        tp = np.pad((weight*yp).cumsum(1),((0,0),(1,0)))
        fp = c-tp
        with np.errstate(invalid='ignore',divide='ignore'):
            prec = tp[:,right]/np.maximum(1,c[:,right])
            fpr = .5*(fp[:,left]+fp[:,right])/fp[:,[-1]]
            ap = (prec*weight[:,pos]).sum(1)/tp[:,-1]
            auc = 1-(fpr*weight[:,pos]).sum(1)/tp[:,-1]
        ans.append(np.stack([ap,auc],-1))
    return np.vstack(ans)


def run():
    d = pd.read_csv(study/'benchmark.csv.gz',float_precision='round_trip')
    v = pd.read_csv(study/'spatial.csv')
    a = pd.read_csv(study/'matched.csv.gz')
    ids = d.groupby(keys).size()
    ind = d.groupby(keys).ngroup().values
    w = np.vstack([np.ones(len(ids),int),bootstrap_ids(ids)])
    y = d.label.values
    metrics = {}
    for m in (*methods,'check'):
        s = d[m+'0'].values
        ap,auc = ranks(y,s,ind,w).T
        np.testing.assert_allclose([ap[0],auc[0]],[average_precision_score(y,s),roc_auc_score(y,s)])
        metrics[m] = dict(ap=ap,auc=auc)
        if m+'_ap' in v:
            for t in ['ap','recall']:
                b = v.groupby(keys)[m+'_'+t].mean().reindex(ids.index)
                metrics[m]['grid_'+t] = (w@b.fillna(0).values)/(w@b.notna().astype(int).values)
    for m,g in a.groupby('method'):
        b = g.groupby(keys)[['either','new_actor']].sum().loc[ids.index]
        assert (g.groupby(keys).size()==ids).all()
        for key in b:
            metrics.setdefault(m,{})[key] = (w@b[key].values)/(w@ids.values)
    table = []
    for m,items in metrics.items():
        for k,z in items.items():
            diff = metrics['path'][k]-z
            assert np.isfinite(z[0])
            table.append([m,k,z[0],*np.nanpercentile(z[1:],[2.5,97.5]),diff[0],
                          *np.nanpercentile(diff[1:],[2.5,97.5]),np.isfinite(diff[1:]).sum()])
    t = pd.DataFrame(table,columns='method metric value lo hi path_minus_method delta_lo delta_hi valid'.split())
    t.to_csv(study/'compared.csv',index=False)
    rows = []
    for ds,g in d.groupby('ds'):
        b = v[v.ds==ds]
        for m in methods:
            y = g.label.values
            pp = g[m+'0'].values
            ap,auc = (average_precision_score(y,pp),roc_auc_score(y,pp)) if len(set(y))==2 else (np.nan,np.nan)
            gap,gr = [b.groupby(keys)[m+'_'+k].mean().mean() if m+'_ap' in b else np.nan for k in ('ap','recall')]
            rows.append((ds,m,g.r.nunique(),len(g),y.sum(),ap,auc,len(b),b.positives.sum(),gap,gr))
    pd.DataFrame(rows,columns='ds method recordings n hits ap auc scenes positives grid_ap grid_recall'.split()).to_csv(study/'by_domain.csv',index=False)
    print(t.round(5).to_string(index=False))
    print('probes',len(v),v.free.sum(),v.positives.sum(),v.ru_ap.count(),v.dropna().groupby(keys).ngroups)
    print('affected by cubature',sum(d.overflow>0),d.overflow.sum(),d.pairs.sum()*120)
    print('32/64',abs(d.check0-d.conditional0).describe())
    print(a.groupby('method')[['either','saved','induced','new_actor']].sum())

if __name__=='__main__':
    run()
