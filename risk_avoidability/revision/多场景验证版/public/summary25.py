"""Checks and summaries for the fresh Waymo following-chain cohort.
Replay of recorded results requires no simulator or proprietary road files."""
from pathlib import Path
import os, gzip, json, sys, hashlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
here=Path(__file__).resolve().parent
home=Path(os.getenv('HOME25','/dev/shm/pub25'))
pols='matched without direct ego bypass'.split()
authors='hybrid ppo pdm beam'.split()
def pairs(q,t):
    return {p for p,i in q['events'].items() if i<=t}
def first(m,k,d):
    return next(((i,o[m][2],o[k][2]) for i,o in d['decisions'] if o[m][2]!=o[k][2]),None)
def near(q,t):
    # d is the positive SAT projection clearance (<=1.5 m). One frame per pair.
    b={}
    for frame,i,j,d in q['close']:
        if frame<=t and q['ego'] not in (i,j) and frame<q['events'].get(f'{i}-{j}',t+1):
            key=(frame,i,j)
            score=.5*(1-d/1.5)  # graded proximity only, no logged impacts
            assert i<j and d>=0 and score>=0
            b[key]=max(b.get(key,0.),score)
    return b
def check(j,bg,r,v):
    assert set(pols)==set(v) and set(authors)<=set(r)
    for key in ('steps','hit','road','goal','events','ego','scenario','used','n','comp'):
        assert r['hybrid'][key]==v['bypass'][key],(j,bg,key)
    t=min(q['steps'] for q in v.values())
    f=pairs(v['bypass'],t)
    rows=[];effects=[]
    for m,q in {**r,**v}.items():
        row={k:q[k] for k in ('j','bg','scenario','n','ego','method','steps','hit','road','goal','used','comp')}
        row.update(any=int(q['hit'] or bool(q['events'])),bgpairs=len(q['events']))
        if m in v:
            for k,u in v.items():
                pos=first(m,k,q)
                assert pos==first(m,k,u),(j,bg,m,k,pos,first(m,k,u))
                if pos is None:
                    for key in ('hit','goal','road','events','steps','close','comp'):
                        assert q[key]==u[key],(j,m,k,key)
                row['diff_'+k]=int(pos is not None)
                row['first_'+k]=int(pos[0]) if pos is not None else -1
            g=pairs(q,t)
            row.update(dict(zip(('choices','responsive','reducible','anchor_diff'),q['stats'])))
            row.update(common_t=t,common_pairs=len(g),new_pairs=len(g-f),new_event=int(bool(g-f)),lost_pairs=len(f-g),bg_event=int(bool(g)),near_integral_s=sum(near(q,t).values())*.1)
            if m!='matched':
                p=v['matched'];h=pairs(p,t)
                a=near(p,t);b=near(q,t)
                drop=sum(max(0,b.get(k,0)-a.get(k,0)) for k in set(a)|set(b))*.1
                rise=sum(max(0,a.get(k,0)-b.get(k,0)) for k in set(a)|set(b))*.1
                np.testing.assert_allclose(rise-drop,(sum(a.values())-sum(b.values()))*.1,atol=1e-10)
                effects.append(dict(j=j,bg=bg,scenario=q['scenario'],compare=m,first_diff=row['first_matched'],common_t=t,
                        removed=' '.join(sorted(g-h)),introduced=' '.join(sorted(h-g)),n_removed=len(g-h),n_introduced=len(h-g),
                        less_s=drop,more_s=rise,delta_s=rise-drop,delta_goal=p['goal']-q['goal'],delta_hit=p['hit']-q['hit'],delta_road=p['road']-q['road']))
        rows.append(row)
    return rows,effects
def run(partial,replay,extra):
    selected=pd.read_csv(here/'chain.csv',dtype={'scenario':str}).set_index('j')
    assert len(selected)==106 and selected.scenario.is_unique
    source=pd.read_csv(here/'cohort.csv.gz',dtype={'scenario':str}).set_index('j')
    assert len(source)==4234 and source.index.is_unique and source.scenario.is_unique and source.sha256.is_unique and source.file.is_unique
    initial=source.query('not included and speed>=2 and moving>=2')
    assert len(initial)==1403 and len(source.query('included'))==510
    s=pd.concat(pd.read_csv(here/f'screen{i}.csv',dtype={'scenario':str}) for i in range(4)).sort_values('j').set_index('j')
    assert s.index.is_unique and set(s.index)<=set(initial.index)
    assert (s.digest==source.loc[s.index].sha256).all()
    pd.testing.assert_frame_equal(s.query('h1<=1.5 and ((0<h2<=2) or cross>=0)'),selected)
    assert (selected.scenario==source.loc[selected.index].scenario).all()
    records=here/'records.jsonl.gz'
    if replay:
        data={(j,bg):(r,v) for j,bg,r,v in map(json.loads,gzip.open(records,'rt'))}
        assert len(data)==len(selected)
    rows=[];eff=[];full=[]
    for j,d in selected.iterrows():
        bg='idm'
        if replay:r,v=data[j,bg]
        else:
            rd=home/'results'
            if partial and not (rd/f'{j}_pair_{bg}.json').exists(): continue
            def load(task):
                return json.loads((rd/f'{j}_{task}_{bg}.json').read_text())
            r,v=load('authors'),load('pair')
            if extra:r.update(load('extra'))
        assert all((u['method'],u['scenario'],u['j'],u['bg'],u['ego'])==(m,d.scenario,j,bg,int(d.ego)) for m,u in {**r,**v}.items())
        assert all('hit' in u for u in {**r,**v}.values())
        job,changes=check(j,bg,r,v)
        full.append([j,bg,r,v]);rows+=job;eff+=changes
    df=pd.DataFrame(rows);e=pd.DataFrame(eff)
    g=df.groupby('method')
    cols='hit road goal any bgpairs common_pairs new_pairs lost_pairs used diff_bypass diff_ego diff_direct diff_without choices responsive reducible near_integral_s'.split()
    agg=g[cols].sum(min_count=1)
    agg.insert(0,'n',g.size())
    for k in ['choices','responsive','reducible']:agg['n_'+k]=g[k].agg(lambda a:(a>0).sum() if a.notna().any() else np.nan)
    agg['comfort_mean']=g.comp.mean()
    print(agg.round(4).to_string())
    change=[]
    for m,b in e.groupby('compare'):
        x=b.delta_s
        pos=int((x>1e-8).sum());neg=int((x< -1e-8).sum())
        p=binomtest(neg,neg+pos,.5).pvalue if neg+pos else 1.
        rng=np.random.default_rng(2301)
        boot=rng.choice(x.values,(20000,len(x)),replace=True).mean(1)
        lo,hi=np.quantile(boot,[.025,.975])
        change.append(dict(compare=m,n=len(b),switched=(b.first_diff>=0).sum(),removed=b.n_removed.sum(),introduced=b.n_introduced.sum(),
                         lower=neg,higher=pos,delta_mean_s=x.mean(),lo=lo,hi=hi,sign_p=p))
    c=pd.DataFrame(change)
    print(c.to_string(index=False))
    w=e.query("compare=='without' and first_diff>=0")
    print(w[['j','first_diff','common_t','n_removed','n_introduced','less_s','more_s','delta_s','delta_goal']].round(4).to_string(index=False))
    if not partial and not replay:
        with gzip.open(records,'wt') as h:
            for rec in full:h.write(json.dumps(rec,separators=(',',':'))+'\n')
    if not partial:
        for key,table in [('summary',agg.reset_index()),('episodes',df),('contrasts',c),('changes',e),('switches',w)]:
            path=here/(key+'.csv')
            text=table.to_csv(index=False,float_format='%.12g')
            if replay:assert path.read_text()==text,key
            else:path.write_text(text)
if __name__=='__main__':
    run('--partial' in sys.argv,'--replay' in sys.argv,'--extra' in sys.argv)
