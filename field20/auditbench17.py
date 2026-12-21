import pandas as pd,numpy as np, json, gzip,os,sys
from analysis5 import root,dif
from pathlib import Path
D=root/'x17'
bench='hybrid pdm ppo conditioned_normal conditioned_aggr conditioned_caut beam smart'.split()
ours='paired remove average ego bypass'.split()
def close(v,t,ego):
    g={}
    for u,i,j,x in v['close']:
        if u<=t and ((v['ego'] in (i,j))==ego):
            g[i,j]=max(g.get((i,j),0.),1. if x==0 else .5*(1-x/1.5))
    return g
def inc(g,ref):
    return max([0.]+[v-ref.get(k,0.) for k,v in g.items()])
def run(partial=False,replay=False):
    path=D/'runs.jsonl.gz'
    if replay:
        raw={(v['j'],v['method'],v['bg']):v for v in map(json.loads,gzip.open(path,'rt'))}
    else:U=Path(os.environ['U'])
    rows=[];jobs=[];skip=[];err=[]
    scr=pd.concat(pd.read_csv(p) for p in sorted(D.glob('screen_*.csv')))
    assert len(scr)==2560 and scr.j.nunique()==2560
    for j,sc in zip(scr[scr.included].j,scr[scr.included].scenario):
        for bg in ['idm','ppo']:
            r={}
            for m in ours+bench:
                if replay:v=raw.get((j,m,bg))
                else:
                    f=U/('base17' if m in bench else 'evaluated17')/f'{j}_{m}_{bg}.json'
                    v=json.loads(f.read_text()) if f.exists() else None
                if v is None:continue
                assert (v['method'],v['j'],v['bg'],v['scenario'])==(m,j,bg,sc)
                jobs.append(v);r[m]=v
            if any('hit' not in z for z in r.values()):
                assert partial or all(m in r for m in ['hybrid','beam','smart','paired']) and all('hit' not in z for z in r.values())
                skip.append((j,bg));continue
            if any(m not in r for m in (ours if partial else ours+bench)):
                if partial:continue
                raise RuntimeError((j,bg,list(r)))
            assert len({(v['ego'],v['n']) for v in r.values()})==1
            if 'hybrid' in r:
                for key in ['steps','hit','road','goal','events','used']:
                    if r['bypass'][key]!=r['hybrid'][key]:err.append([j,bg,key])
            t=min(r[m]['steps'] for m in ours)
            for m,v in r.items():
                row={k:v[k] for k in ['j','scenario','method','bg','n','ego','steps','hit','road','goal','used','changed','delta','alarms','Q','both'] if k in v}
                row.update(events=len(v['events']),duration=t,switch=int('remove' not in r['paired']['reuse']))
                if m in ours:
                    for key,is_ego in [('fore',True),('back',False)]:
                        h=close(r['bypass'],t,is_ego);g=close(v,t,is_ego)
                        row[key]=inc(g,h);row[key+'_peak']=max([0.]+list(g.values()))
                        row[key+'_new']=int(any(x==1 and h.get(p,0)<1 for p,x in g.items()))
                    row['added']=sum(int(st<=t and r['bypass']['events'].get(p,t+1)>t) for p,st in v['events'].items())
                rows.append(row)
    print('skips',len(skip),'mismatches',len(err),err[:5])
    if not rows:return
    a=pd.DataFrame(rows);a['extra']=a.fore+a.back
    sums=a.groupby(['bg','method'])[['j','hit','road','goal','events','changed','delta','alarms','Q','both','fore','back','fore_new','back_new','added','switch']].sum().round(4)
    sums.j=a.groupby(['bg','method']).size()
    print(sums[['j','hit','road','goal','events','delta','fore','back','added','switch']].to_string())
    comps=[]
    for bg,l in a.groupby('bg'):
        y=l[l.method=='paired'].set_index('j')
        for key,ref in l.groupby('method'):
            x=ref.set_index('j')
            if not x.index.equals(y.index):continue
            for score in ['hit','road','goal']:
                comps.append([bg,key,score,*dif(x[score],y[score])])
            if key=='remove':
                z=y[y.switch==1];s=x.loc[z.index]
                print(bg,'changed',[(j,round(s.back[j]-z.back[j],3),round(s.fore[j]-z.fore[j],3),int(s.hit[j]-z.hit[j])) for j in z.index][:22])
    if partial:return
    assert not err,err[:5]
    assert len(a)==(618-len(skip))*13
    if not replay:
        with gzip.open(path,'wt') as f:
            for v in jobs:f.write(json.dumps(v)+'\n')
    sums.to_csv(D/'summary_public.csv')
    a.to_csv(D/'public.csv',index=False)
    pd.DataFrame(comps,columns='bg ref metric on_to_off off_to_on pp lower upper p'.split()).to_csv(D/'paired_public.csv',index=False)
if __name__=='__main__':run('--partial' in sys.argv,'--replay' in sys.argv)
