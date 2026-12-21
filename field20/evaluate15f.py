from pathlib import Path
import pandas as pd, numpy as np,sys,json,gzip,itertools,os
from analysis5 import dif
V=Path(__file__).parent
D=V/'study/x15'
P=V/'study/nine'
def public(pack):
    ids=pd.read_csv(P/'screen_2592.csv').query('included').set_index('j')
    bg=['idm','ppo']
    algs='pdm ppo conditioned_normal conditioned_caut conditioned_aggr smart hybrid field wide solo14 noq3 single3 shadow'.split()
    fname=D/'public.jsonl.gz'
    if pack:
        root=Path(os.environ['U'])
        with gzip.open(fname.with_suffix('.part'),'wt') as f:
            for j in ids.index:
                for b in bg:
                    for m in algs:
                        p=root/('log15' if m in algs[:7] else 'log' if m=='protect' else 'checked15')/f'{j}_{m}_{b}.json'
                        if not p.exists() and 'hit' not in json.loads((root/f'checked15/{j}_field_{b}.json').read_text()):continue
                        a=json.loads(p.read_text())
                        assert (a['j'],a['bg'],a['method'])==(j,b,m)
                        print(json.dumps(a),file=f)
        fname.with_suffix('.part').replace(fname)
    with gzip.open(fname) as f:rows=[json.loads(l) for l in f]
    t=pd.DataFrame(rows)
    assert not t.duplicated(['j','method','bg']).any()
    assert set(t.j)==set(ids.index) and ids.scenario.is_unique
    assert np.array_equal(t.scenario,ids.loc[t.j].scenario) and np.array_equal(t.ego,ids.loc[t.j].ego)
    assert t.groupby('j').hit.count().isin([0,2*len(algs)]).all()
    q=t.dropna(subset=['hit']).copy()
    assert q.checks.dropna().gt(0).all()
    for m in algs[7:]:
        a=q[q.method==m]
        assert a.steps.eq(a.checks).all()
        if m!='protect':assert a['used'].eq(a.both).all()
    main=q[q.method=='field']
    agreement=[]
    for row in main.itertuples():
        for m,meta in row.reuse.items():
            if m not in algs[7:]:continue
            t1=q[(q.bg==row.bg)&(q.j==row.j)&(q.method==m)].iloc[0]
            assert all(getattr(row,key)==t1[key] for key in ('steps','used','events','comp','hit','goal','road')), (row.j,row.bg,m)
            agreement.append([row.j,row.bg,m])
    pd.DataFrame(agreement,columns=['j','bg','method']).to_csv(D/'command_agreement.csv',index=False)
    q['events_n']=q.events.map(len)
    totals=q.groupby(['bg','method'])['steps hit road goal events_n used changed delta Q checks'.split()].sum().astype(int)
    totals['n']=q.groupby(['bg','method']).size()
    totals['reused']=q.identical.notna().groupby([q.bg,q.method]).sum()
    totals.to_csv(D/'public.csv')
    ps=[]
    for (b,j),g in q.groupby(['bg','j']):
        a=g.set_index('method')
        assert all(a.loc["shadow",k]==a.loc["hybrid",k] for k in ["used","comp","hit","goal","steps","road"]), (b,j)
        assert a.loc['shadow','events']==a.loc['hybrid','events'], (b,j)
        for m in algs:
            f=a.loc['field'];r=a.loc[m];limit=min(f.steps,r.steps)
            se=lambda x:{k for k,v in x.events.items() if v<=limit}
            x,y=se(r),se(f)
            ps.append([b,j,m,limit,len(x),len(y),len(x-y),len(y-x),int(r.hit>f.hit),int(r.hit<f.hit),int(r.goal>f.goal),int(r.goal<f.goal)])
    res=pd.DataFrame(ps,columns='bg j method steps old new removed added avoided induced lost gained'.split())
    res.to_csv(D/'public_pairs.csv',index=False)
    print(totals);print(res.query("method in ['hybrid','wide','solo14']").groupby(['bg','method']).sum())
if __name__=='__main__':

    if 'public' in sys.argv:public('pack' in sys.argv)

