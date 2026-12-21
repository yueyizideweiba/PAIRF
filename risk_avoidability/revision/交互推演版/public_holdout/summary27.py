"""Replay all recorded evaluations without maps, simulators or model weights."""
from pathlib import Path
import gzip, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest
B=Path(__file__).resolve().parent
home=Path(os.getenv('HOME25','/dev/shm/pub27'))
policies='matched without direct ego nested bypass'.split()
stress='--ppo' in sys.argv
planners=['hybrid'] if stress else 'hybrid ppo pdm beam'.split()
prefix='ppo_' if stress else ''
def relief(d):
    s=np.asarray(d)
    lower=int((s<-1e-8).sum());higher=int((s>1e-8).sum())
    p=binomtest(lower,lower+higher,.5).pvalue if lower+higher else 1.
    rng=np.random.default_rng(2701)
    vals=rng.choice(s,(20000,len(s)),replace=True).mean(1)
    lo,hi=np.quantile(vals,[.025,.975])
    return dict(lower=lower,higher=higher,sign_p=p,delta_sum=s.sum(),delta_mean=s.mean(),lo_mean=lo,hi_mean=hi)
def margins(q,t):
    # Projected (not Euclidean) separations of active actors, pre-contact only.
    b={}
    for frame,i,j,d in q['close']:
        if frame<=t and q['ego'] not in (i,j) and frame<q['events'].get(f'{i}-{j}',t+1):
            assert 0<=d<=1.5 and i<j
            key=(frame,i,j)
            b[key]=max(b.get(key,0.),.5*(1-d/1.5))
    return b
def first(q,m,k):
    return next(((i,o[m][15],o[m][2],o[k][2]) for i,o in q['decisions'] if o[m][2]!=o[k][2]),None)
def check(j,bg,u,v):
    assert set(u)==set(planners) and set(v)==set(policies)
    for key in ('n','steps','used','hit','goal','road','events','comp'):
        assert v['bypass'][key]==u['hybrid'][key],(j,key)
    t=min(q['steps'] for q in v.values())
    def pairs(q): return {p for p,i in q['events'].items() if i<=t}
    baseline=pairs(v['ego'])
    rows=[];effects=[];firsts=[]
    for m,q in {**u,**v}.items():
        row={k:q[k] for k in ('j','bg','scenario','n','ego','method','steps','hit','road','goal','used','comp')}
        row.update(any_contact=int(q['hit'] or bool(q['events'])),bgpairs=len(q['events']),pairs_list=' '.join(sorted(q['events'])))
        if m in v:
            for k,r in v.items():
                pos=first(q,m,k)
                assert pos==first(r,m,k),(j,bg,m,k,pos,first(r,m,k))
                if pos is None:
                    for key in ('hit','goal','road','events','steps','close','comp'):
                        assert q[key]==r[key],(j,m,k,key)
                row['diff_'+k]=int(pos is not None)
                row['first_'+k]=int(pos[1]) if pos is not None else -1
            a,b,c,d,e=q['stats']
            assert q['used']>=a>=b>=c and b>=d and b>=e
            row.update(choices=a,responsive=b,reducible=c,responsive15=d,distinct=e)
            near=margins(q,t)
            row.update(common_t=t,common_pairs=len(pairs(q)),new_pairs=len(pairs(q)-baseline),lost_pairs=len(baseline-pairs(q)),near_s=sum(near.values())*.1,
                       adapted=sum((z[m][2]>=15) for _,z in q['decisions']))
            if m!='matched':
                p=v['matched'];g=pairs(p);h=pairs(q)
                ca=margins(p,t);cb=near
                drop=sum(max(0,cb.get(k,0)-ca.get(k,0)) for k in sorted(set(ca)|set(cb)))*.1
                rise=sum(max(0,ca.get(k,0)-cb.get(k,0)) for k in sorted(set(ca)|set(cb)))*.1
                np.testing.assert_allclose(rise-drop,(sum(ca.values())-sum(cb.values()))*.1,atol=1e-10)
                effects.append(dict(j=j,bg=bg,scenario=q['scenario'],compare=m,first_diff=row['first_matched'],common_t=t,
                        removed=' '.join(sorted(h-g)),introduced=' '.join(sorted(g-h)),n_removed=len(h-g),n_introduced=len(g-h),
                        less_s=drop,more_s=rise,delta_s=rise-drop,delta_goal=p['goal']-q['goal'],delta_hit=p['hit']-q['hit'],delta_road=p['road']-q['road']))
                pos=first(p,'matched',m)
                if pos is not None:
                    i,step,ia,ib=pos
                    choices=dict(p['decisions'])[i]
                    assert choices==dict(q['decisions'])[i]
                    for option in ('matched',m):
                        r=choices[option]
                        assert r[4]>=0 and r[11]+r[3]>=r[10]-1e-12
                        firsts.append(dict(j=j,bg=bg,compare=m,step=step,option=option,index=r[2],ego_index=r[1],anchor=r[6],
                         n_ok=r[7],N=r[11],P=r[3],D=r[10],separation=r[11]+r[3]-r[10],relative_cost=r[12]-r[4]))
        rows.append(row)
    return rows,effects,firsts
def main(replay,partial):
    selected=pd.read_csv(B/'chain.csv',dtype={'scenario':str}).set_index('j')
    assert len(selected)==14 and selected.scenario.is_unique and selected.digest.is_unique
    assert (selected['cross'].ge(0)|(selected.h1.le(3.5)&selected.h2.between(0,3.5,inclusive='right'))).all()
    path=B/(prefix+'records.jsonl.gz')
    if replay:
        data={(j,bg):(r,v) for j,bg,r,v in map(json.loads,gzip.open(path,'rt'))}
        assert len(data)==len(selected)
    out=[];eff=[];records=[];scores=[]
    for j,d in selected.iterrows():
        bg='ppo' if stress else 'idm'
        if replay:u,v=data[j,bg]
        else:
            paths=[home/'results'/f'{j}_{task}_{bg}.json' for task in ('native' if stress else 'authors','pair')]
            if partial and not all(f.exists() for f in paths):continue
            u,v=[json.loads(f.read_text()) for f in paths]
        assert all((q['method'],q['scenario'],q['j'],q['bg'],q['ego'])==(m,d.scenario,j,bg,int(d.ego)) for m,q in {**u,**v}.items())
        assert all('hit' in q for q in {**u,**v}.values())
        rows,changes,sc=check(j,bg,u,v)
        out+=rows;eff+=changes;records.append([j,bg,u,v]);scores+=sc
    df=pd.DataFrame(out);e=pd.DataFrame(eff)
    g=df.groupby('method')
    cols='hit road goal any_contact bgpairs common_pairs new_pairs lost_pairs used diff_ego diff_direct diff_without diff_nested choices responsive responsive15 reducible distinct adapted near_s'.split()
    agg=g[cols].sum(min_count=1)
    agg.insert(0,'n',g.size())
    for k in ['choices','responsive','reducible','distinct','adapted']:agg['n_'+k]=g[k].agg(lambda a:(a>0).sum() if a.notna().any() else np.nan)
    agg['comfort_mean']=g.comp.mean()
    print(agg.round(4).to_string())
    change=[]
    for m,b in e.groupby('compare'):
        change.append(dict(compare=m,n=len(b),switched=(b.first_diff>=0).sum(),removed=b.n_removed.sum(),introduced=b.n_introduced.sum(),**relief(b.delta_s)))
    c=pd.DataFrame(change)
    print(c.to_string(index=False))
    print(e.query("compare=='without' and first_diff>=0").round(4).to_string(index=False))
    if not partial and not replay:
        with gzip.open(path,'wt') as f:
            for rec in records:f.write(json.dumps(rec,separators=(',',':'))+'\n')
    if not partial:
        for key,table in [('summary',agg.reset_index()),('episodes',df),('contrasts',c),('changes',e),('firsts',pd.DataFrame(scores))]:
            file=B/(prefix+key+'.csv')
            text=table.to_csv(index=False,float_format='%.12g')
            if replay:assert file.read_text()==text,key
            else:file.write_text(text)
if __name__=='__main__':
    main('--replay' in sys.argv,'--partial' in sys.argv)
