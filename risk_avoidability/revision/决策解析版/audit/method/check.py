"""CPU only. Verify first-contact competition, fork denominators and physical action changes."""
from pathlib import Path
import numpy as np, pandas as pd, json, gzip, sys
from sklearn.metrics import roc_auc_score
base=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[2]
index=['suite','seed','case']
def table(scope,keep):
    src=base/scope/'results'
    rows=[]
    for f in sorted(src.glob('*.csv.gz')):
        a=pd.read_csv(f,keep_default_na=False,usecols=index+'mode stop mask passed at e p b n choice sequence'.split())
        rows.append(a[a['mode'].isin(keep)])
    r=pd.concat(rows).set_index(index+['mode']).sort_index()
    assert not r.index.duplicated().any() and len(r)==24576*len(keep)
    r['E']=(r['mask']&7)>0
    r['N']=r['mask']>=8
    r['F']=r['mask']>0
    print(scope,'simultaneous self & other, selected policies',sum(r.E&r.N))
    return {m:r.xs(m,level='mode') for m in keep}
train=pd.concat([pd.read_csv(base/'matched'/(s+'.csv')) for s in ('complete','joint','arrival','clearance','independent')])
assert len(train)==4612 and train.r.min()>.4
print('training min rear speed',train.r.min(),'m/s; duplicates in labels',(train.xego==(train.xego&~train.yego)).all())
print('training outcomes X only ego, Y only ego, Y only other, X only other, both other',
      sum(train.xego&~train.yego),sum(train.yego&~train.xego),sum(train.yother&~train.xother),
      sum(train.xother&~train.yother),sum(train.xother&train.yother))
for scope,full in [('qualify','pairedGate'),('smooth','safeGate')]:
    keep={'stop','throughFree','dropGate','hold',full}
    if scope=='qualify': keep|={'absGate','netGate'}
    d=table(scope,keep)
    for block in range(3):
        lo=73+4*block
        part={k:z.loc[lo:lo+3] for k,z in d.items()}
        g=part[full];s=part['stop'];y=part['throughFree'];dr=part['dropGate']
        fork=g['at']>=0
        assert np.array_equal(fork,s.sequence!=y.sequence)
        assert len(g)==8192
        lab=(y.N&~s.N)[fork]
        print('Block','ABC'[block],'forks',sum(fork),'positives',sum(lab),'AUC',round(roc_auc_score(lab,g.p[fork]),6))
        if scope=='qualify':
            go=((g.b>g.p+1e-10)|(g.e>=.05))&fork
            for k,need in [('dropGate',go),('pairedGate',go&(g.p<.05)),('netGate',go&((g.p-g.b)<.05)),('absGate',go&((g.p+g.n)<.05))]:
                z=part[k]
                assert np.array_equal(z.choice==37,need)
                for f in ['sequence','stop','mask','passed']:
                    assert np.array_equal(z[f],np.where(need,y[f],s[f]))
        for ref in ('stop','dropGate'):
            a=part[ref]
            vals=[sum(expr)for expr in (a.sequence!=g.sequence,a.E&~g.E,g.E&~a.E,
                a.N&~g.N,~a.N&g.N,a.N&g.E,a.E&g.N,a.F&~g.F,~a.F&g.F,g.N&~a.N&~part['hold'].F)]
            print(ref,'->',full,'changes, -E,+E,-N,+N,N->E,E->N,-any,+any,+N if hold clear',*vals)
archive=json.loads(gzip.decompress((base/'public/response/result.json.gz').read_bytes()))
data=pd.read_csv(base/'public/response/selected.csv')
assert data.scenario.nunique()==len(data)==39
print('scenes',len(data),'official ego',sum(data.ego==data.orig),'replacement',sum(data.ego!=data.orig))
for bg in ('idm','ppo'):
    sums=[];control_changes=[];comparisons=[];gains=[]
    for q in data.itertuples():
        m=archive[f'{q.j}_matched_{bg}'];off=archive[f'{q.j}_locked_{bg}']
        def fetch(k):return m[m[k].get('identical',k)]
        x=fetch('pairwise')
        for k in ('ego','direct','drop','nominal'):
            y=fetch(k)
            if k=='nominal':
                assert all(y[f]==off['ppo'][f] for f in ('hit','goal','road','steps','comp','events'))
            assert y['events']==x['events']
            if k=='drop' and [z['cmd'] for z in x['log']]!=[z['cmd'] for z in y['log']]:control_changes.append(q.j)
        for k in ('pdm','hybrid','ppo'):
            z=off[k]
            comparisons.append([k,z['hit'],z['goal'],len(z['events'])])
            assert z['events']==x['events']
        l=x['log'];sums.append([x['hit'],x['goal'],len(x['events']),sum(t==1 for t in x['events'].values()),len(l),sum(bool(r['pairs'])for r in l),sum(r['integral_peaks'] for r in l)])
    print(bg,'self,goal,pairs,first-step,decisions,variable,split',np.sum(sums,axis=0),'drop changes',control_changes)
    print(pd.DataFrame(comparisons,columns=['method','self','goal','pairs']).groupby('method').sum())
