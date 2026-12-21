from pathlib import Path
import pandas as pd, numpy as np,sys,json,gzip,itertools,os
from analysis5 import dif
V=Path(__file__).parent
D=V/'study/new'
P=V/'study/nine'
def sim():
    stats=[];effects=[]; details=[]
    for split,group,kinds in [('primary','base',['merge','cutbrake','abort','cross','resume']),('fresh','new',['timid','hesitate','signal']),('fresh','blind',['occluded']),('fresh','aware',['aware']),('final','restart',['restart'])]:
        bag={}
        for m in ['hold','solo14','protect','nop','tier','resid']+([] if group=='restart' else ['rbase']):
            folder=P if (m=='protect' and split=='primary') else D
            files=[]
            for k in kinds:
                f,=folder.glob(f'{split}_{k}_*_*_{m}.csv')
                t=pd.read_csv(f)
                assert np.array_equal(t.case,np.arange(len(t))) and (t.policy==m).all()
                assert (t.hit==(t.bg|t.ego)).all() and t.kind.eq(k).all()
                files.append(t)
            bag[m]=pd.concat(files).set_index(['kind','case']).sort_index()
            a=bag[m];h=bag['hold'];q=~h.hit
            assert h.index.equals(a.index)
            a['newbg']=q&a.bg;a['newall']=q&a.hit
            stats.append([group,m,len(a),int(a.hit.sum()),a.ego.sum(),a.bg.sum(),a.success.sum(),q.sum(),a.newbg.sum(),a.newall.sum(),a.progress.mean(),a.rear_brake.mean(),a.changed.gt(0).sum()])
            details.append(a[['hit','bg','ego','newbg','newall','success','progress']].add_suffix('_'+m).assign(group=group))
        for m,r in bag.items():
            for k in ['hit','bg','ego','success','newbg','newall']:
                a=bag['tier']
                q=(~h.hit) if k.startswith('new') else np.ones(len(a),bool)
                effects.append([group,m,k,q.sum(),r[k].sum(),a[k].sum(),*dif(r[k][q],a[k][q])])
    s=pd.DataFrame(stats,columns='group policy n hit ego bg success clear newbg newall progress rear changes'.split())
    e=pd.DataFrame(effects,columns='group policy metric n before after avoided added pp low high p'.split())
    s.to_csv(D/'sim.csv',index=False);e.to_csv(D/'effects.csv',index=False)
    print(s[~s.policy.isin(['rbase','hold'])].round(3).to_string(index=False))
    print(e.query("group=='base' & policy in ['protect','solo14','nop'] & metric in ['hit','newbg']").round(4).to_string(index=False))
def public(pack):
    ids=pd.read_csv(P/'screen_1632.csv').query('included').set_index('j')
    bg=['idm','ppo']
    algs='pdm ppo conditioned_normal smart hybrid protect solo14 single noq nop rbase resid shadow tier'.split()
    fname=D/'public.jsonl.gz'
    if pack:
        root=Path(os.environ['U'])
        with gzip.open(fname.with_suffix('.part'),'wt') as f:
            for j in ids.index:
                for b in bg:
                    for m in algs:
                        p=root/('log14' if m in algs[:5] else 'log' if m=='protect' else 'checked')/f'{j}_{m}_{b}.json'
                        if not p.exists() and 'hit' not in json.loads((root/f'checked/{j}_tier_{b}.json').read_text()):continue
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
    for m in algs[5:]:
        a=q[q.method==m]
        assert a.steps.eq(a.checks).all()
        if m!='protect':assert a['used'].eq(a.both).all()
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
            f=a.loc['tier'];r=a.loc[m];limit=min(f.steps,r.steps)
            se=lambda x:{k for k,v in x.events.items() if v<=limit}
            x,y=se(r),se(f)
            ps.append([b,j,m,limit,len(x),len(y),len(x-y),len(y-x),int(r.hit>f.hit),int(r.hit<f.hit),int(r.goal>f.goal),int(r.goal<f.goal)])
    res=pd.DataFrame(ps,columns='bg j method steps old new removed added avoided induced lost gained'.split())
    res.to_csv(D/'public_pairs.csv',index=False)
    print(totals);print(res.query("method in ['hybrid','nop','solo14']").groupby(['bg','method']).sum())
if __name__=='__main__':
    if 'sim' in sys.argv:sim()
    if 'public' in sys.argv:public('pack' in sys.argv)

