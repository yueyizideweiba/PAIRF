"""Recompute paper counts and event-level paired outcomes from released episode logs."""
from pathlib import Path
import os,json,gzip,sys
import numpy as np,pandas as pd
from scipy.stats import binomtest
B=Path(__file__).parent
motorway=set(pd.read_csv(B/'motorway_cases.csv').j)
def collect():
 d=Path('results')
 pairs=[]
 for path in sorted(d.glob('*_pair_*.json')):
    j,_,bg=path.stem.split('_');j=int(j)
    z=json.loads(path.read_text())
    if j not in motorway:z.update(json.loads((d/f'{j}_extended_{bg}.json').read_text()))
    if j<13000:
        task='authors' if j<=9417 else 'all'
        z.update(json.loads((d/f'{j}_{task}_{bg}.json').read_text()))
        if j not in motorway:z['smart']=json.loads((d/f'{j}_smart_idm.json').read_text())
    pairs.append((j,bg,z))
 if '--stress' in sys.argv:
    for path in sorted(d.glob('*_stress_ppo.json')):
        j=int(path.name.split('_')[0]);z=json.loads(path.read_text())
        pairs.append((j,'ppo',z))
    assert len(pairs)==212,len(pairs)
 else:assert len(pairs)==143,len(pairs)
 probe=[]
 for path in sorted(Path('probe').glob('*.json')):
    t,i=map(int,path.stem.split('_'))
    v=json.loads(path.read_text());probe.append(dict(step=t,i=i,hit=v['hit'],offroad=v['road'],goal=v['goal'],steps=v['steps'],pair=' '.join(sorted(v['events'])),first=v['events'].get('6-11',0)))
 pd.DataFrame(probe).sort_values(['step','i']).to_csv(B/'probe_results.csv',index=False)
 with gzip.open(B/'episodes.jsonl.gz','wt') as out:
    for r in sorted(pairs,key=lambda v:(v[0],v[1])):out.write(json.dumps(r,separators=(',',':'))+'\n')
def split(j):
 if j in motorway:return 'motorway'
 if j<=9417:return 'waymo_random'
 if j<12000:return 'waymo_select'
 if j<=12016:return 'nuplan_random'
 if j<13000:return 'nuplan_select'
 return 'waymo_role'
def near(v,t):
 vals={}
 for f,i,j,d in v['close']:
    if f>t or f>=v['events'].get(f'{i}-{j}',999) or v['ego'] in (i,j):continue
    vals[f,i,j]=max(vals.get((f,i,j),0.),.5*max(0,1-d/1.5))
 return sum(vals.values())*.1
def first(v,m,h):
 return next(((n,g[m][15],g[m][2],g[h][2]) for n,g in v['decisions'] if g[m][2]!=g[h][2]),None)
def ci(a):
 rng=np.random.default_rng(45117)
 x=np.array(a);lo,hi=np.percentile(rng.choice(x,(20000,len(x)),replace=True).mean(1),[2.5,97.5])
 cut=x[np.abs(x)>1e-8]
 return dict(avg=x.mean(),sum_delta=x.sum(),lo=lo,hi=hi,lower=(x< -1e-8).sum(),higher=(x>1e-8).sum(),p=binomtest((cut<0).sum(),len(cut),.5).pvalue if len(cut) else 1.)
def summarize():
 outputs=[];inc=[];changes=[];paired=[]
 for j,bg,run in map(json.loads,gzip.open(B/'episodes.jsonl.gz','rt')):
    base=run['hybrid'];bypass=run['bypass'];q=run['guard']
    for key in ['steps','hit','road','goal','n','used','events','comp']:
        assert bypass[key]==base[key],(j,bg,key)
    info={'batch':split(j),'bg':bg,'j':j,'scenario':q['scenario']}
    t=min(v['steps'] for v in run.values() if 'close' in v)
    pairs=lambda v:{k for k,f in v['events'].items() if f<=t}
    for m,v in run.items():
        assert v['j']==j and v['scenario']==q['scenario'] and v['bg']==bg and v['method']==m
        row=dict(**info,method=m,n=v['n'],ego=v['ego'],steps=v['steps'],hit=v['hit'],road=v['road'],goal=v['goal'],pass_clean=int(v['goal'] and not v['road'] and not v['hit'] and not v['events']),all_hit=int(v['hit'] or bool(v['events'])),pairs=len(v['events']),comfort=v['comp'],events=' '.join(k+'@'+str(f) for k,f in v['events'].items()))
        if 'scope' in v:
            assert v['used']==len(v['scope'])
            eligible,responsive,reducible,old,diff=v['stats']
            assert eligible>=responsive>=diff and responsive>=reducible
            assert [sum(int(r[1]>1) for r in v['scope']),sum(r[2] for r in v['scope']),sum(r[4] for r in v['scope'])]==[eligible,responsive,diff]
            row.update(pdm=v['used'],eligible=eligible,variable=responsive,positive=reducible,old=old,split_peaks=diff,ego_changes=v['delta'],base_changes=v['changed'],near=near(v,t),common_t=t,controlled=int(responsive>0),any_ego_change=int(v['delta']>0))
            for pair,time in v['events'].items():
                prior=[u for u in v['scope'] if u[0]<time and u[1]>1]
                ts=[u[0] for u in prior if pair in u[3]]
                inc.append(dict(**info,method=m,pair=pair,tick=time,eligible=len(prior),responsive=len(ts),covered=int(bool(ts)),ticks=' '.join(map(str,ts))))
            for h in ('noP','peak','ego','free','bypass','meanD','pairlimit','scaleD'):
                if m!='guard':break
                ref=run[h];pos=first(v,m,h)
                assert pos==first(ref,m,h),(j,m,h)
                if pos is None:
                    for k in ('steps','goal','hit','road','close','comp','events'):assert v[k]==ref[k],(j,m,h,k)
                else:
                    n,step,ia,ib=pos;w=dict(v['decisions'])[n];assert w==dict(ref['decisions'])[n]
                    for name in (m,h):
                        r=w[name];changes.append(dict(**info,against=h,method=name,step=step,action=r[2],ego_index=r[1],anchor=r[6],eligible=r[7],D=r[10],N=r[11],P=r[3],gap=r[11]+r[3]-r[10],cost=r[12]-r[4]))
                count=sum(int(g[m][2]!=g[h][2]) for _,g in v['decisions'])
                paired.append(dict(**info,against=h,different=int(pos is not None),different_choices=count,added=' '.join(sorted(pairs(v)-pairs(ref))),removed=' '.join(sorted(pairs(ref)-pairs(v))),introduced=len(pairs(v)-pairs(ref)),eliminated=len(pairs(ref)-pairs(v)),hit=v['hit']-ref['hit'],road=v['road']-ref['road'],goal=v['goal']-ref['goal'],pairs=len(pairs(v))-len(pairs(ref)),near=near(v,t)-near(ref,t),t=t))
        outputs.append(row)
 tab=pd.DataFrame(outputs);block=['batch','bg','method']
 def save(a,name):
    a.to_csv(B/(name+'.csv'),index=False,float_format='%.10g')
 save(tab,'runs');save(pd.DataFrame(changes),'changes')
 c=pd.DataFrame(inc);save(c,'contacts')
 sub=tab.groupby(block)
 sums=sub[['hit','road','goal','pass_clean','all_hit','pairs','pdm','eligible','variable','positive','old','split_peaks','base_changes','ego_changes','near','controlled','any_ego_change']].sum(min_count=1)
 sums.insert(0,'episodes',sub.size());sums['mean_comfort']=sub.comfort.mean()
 sums=sums.join(c.groupby(block)[['eligible','responsive','covered']].sum().add_prefix('involved_'))
 save(sums.reset_index(),'summary')
 pairs=pd.DataFrame(paired);save(pairs,'paired')
 comp=[]
 for (b,g,h),a in pairs.groupby(['batch','bg','against']):
    for metric in ('hit','road','goal','pairs','near'):
        comp.append(dict(batch=b,bg=g,against=h,metric=metric,n=len(a),changed_scenes=a.different.sum(),changed_steps=a.different_choices.sum(),added=a.introduced.sum(),removed=a.eliminated.sum(),**ci(a[metric])))
 save(pd.DataFrame(comp),'contrasts')
 print(sums.reset_index().query("method=='guard'").to_string(index=False))
 print('episodes',len(tab),'groups',len(sums))
if __name__=='__main__':
 if '--collect' in sys.argv:collect()
 summarize()
