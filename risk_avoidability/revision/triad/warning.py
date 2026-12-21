"""Original risk identification from the archived predictor and held-recording thresholds."""
from analysis_triad import *
from tools import score_holdout as sc
from tools.score_risk_methods import intervals,longest_run
import glob,json
def data():
    base='runs/benchmark/cpool/*.json'
    cases=sc.load([base],['runs/benchmark/labels_pred/*.json'],['runs/benchmark/labels_onset/*.json'],3,3)
    raw=[q for path in sorted(glob.glob(base)) for q in json.load(open(path))['cases']]
    keep=set(pd.read_csv(old/'proxy.csv.gz')[keys].itertuples(index=False,name=None))
    raw=[c for c in raw if len(c['rows'])>=10 and (c['dataset'],c['recording'],c['ego'],c['rows'][0]['frame']) in keep]
    print(len(raw),len(cases))
    assert len(raw)==len(cases)==168
    oldrows=[]
    for j,(q,c) in enumerate(zip(raw,cases)):
        assert len(c['y'])==len(q['rows']) and all(c[k]==q[k] for k in ('ego','recording','dataset'))
        for row,truth,on in zip(q['rows'],c['y'],c['y_onset']):
            oldrows.append([c['dataset'],c['recording'],c['ego'],row['frame'],j,truth,on,row['ours'],row['s_ttc'],row['s_rss']])
    d=pd.DataFrame(oldrows,columns=keys+['case','truth','on','v1','TTC','RSS'])
    for path in [out/'ea_warning.csv.gz',old/'proxy.csv.gz',old/'proxy_gssm.csv.gz']:
        x=pd.read_csv(path)
        d=d.merge(x[keys+list(x.columns.difference(d.columns))],on=keys,validate='1:1')
    assert len(d)==20804 and np.array_equal(d.truth,d.label) and np.array_equal(d.on,d.onset)
    d=d.merge(pd.read_csv(out/'fresh.csv.gz').rename(columns={'block':'veto','ru':'unknown'}),on=keys,validate='1:1')
    assert np.allclose(d.v1,d.archived,atol=1e-6)
    d.EA=d.EA.rank()
    return d
def count(g,a):
    y=g.truth.values>0;alarm=np.array(a,dtype=bool)
    duration=[];advance=[]
    for _,c in g.assign(alarm=alarm).groupby('case'):
        aa=c.alarm.values
        last=0
        for start,end in intervals(c.on.values):
            duration.append(longest_run(aa[start:end+1])/(end-start+1))
            t=np.flatnonzero(aa[max(last,start-62):start])
            advance.append((start-max(last,start-62)-t[0])*.08 if len(t) else 0)
            last=end+1
    return [len(g),len(duration),alarm[y].mean(),alarm[~y].mean(),np.mean(duration),np.mean(advance),np.mean(np.array(advance)>0)]
def run():
    d=data()
    res=[]
    for name in ['refresh','v1','TTC','RSS','EA','s_ttc_qtp','block','ours','GSSM','ru','conditional']:
        for ds,g in d.groupby('ds'):
            for mode in ['same','held']:
                a=np.zeros(len(g),bool)
                for r in g.r.unique():
                    neg=g.loc[(g.r.ne(r)|(mode=='same'))&g.truth.eq(0),name].to_numpy()
                    # At most floor(10% of held-in negatives), including ties.
                    t=np.sort(neg)[-(len(neg)//10+1)]
                    a[g.r.eq(r)]=g.loc[g.r==r,name]>t
                res.append([name,ds,mode,*count(g,a),AP(g.truth,g[name]),AUC(g.truth,g[name])])
    v=pd.DataFrame(res,columns='name ds mode n intervals tpr fpr tdcr ttw cover ap auc'.split())
    v.to_csv(out/'warning.csv',index=False)
    print(v.groupby(['name','mode']).mean(numeric_only=True).round(4).to_string())
if __name__=='__main__':run()
