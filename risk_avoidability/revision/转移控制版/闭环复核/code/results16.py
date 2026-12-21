from pathlib import Path
import pandas as pd,numpy as np,sys,os,json,gzip,hashlib
from analysis5 import dif
V=Path(__file__).parent;D=V/'study/x15'
def read(p):
    with gzip.open(p,'rt') as f:return [json.loads(t) for t in f]
def compare(pack=False):
    seed=pd.read_csv(D/'screen_2592.csv').query('included').set_index('j')
    path=D/'trigger16.jsonl.gz'
    if pack:
        root=Path(os.environ['U'])/'gate16'
        with gzip.open(path.with_suffix('.tmp'),'wt') as f:
            for j in seed.index:
                for b in ['idm','ppo']:
                    for m in ['trigger','skipP']:
                        src=root/f'{j}_{m}_{b}.json'
                        row=json.loads(src.read_text())
                        assert row['method']==m and row['bg']==b and row['j']==j
                        print(json.dumps(row),file=f)
                        if 'hit' not in row: break
        path.with_suffix('.tmp').replace(path)
    data=read(path)
    base=read(D/'public.jsonl.gz')
    truth={(r['j'],r['bg'],r['method']):r for r in data+base if 'hit' in r}
    assert len(truth)==284*2*15
    assert len(data)==284*4+12
    idx={b:sorted(j for j in seed.index if (j,b,'hybrid') in truth) for b in ['idm','ppo']}
    assert idx['idm']==idx['ppo'] and len(idx['idm'])==284
    cmp=['steps','events','hit','road','goal','comp','used']
    pairs=[];sa=[];alarm=[]
    for b,jj in idx.items():
        for j in jj:
            a=truth[j,b,'trigger']
            for m in ['trigger','skipP']:
                k=truth[j,b,m]
                assert k['checks']==k['steps'] and k['ego']==seed.loc[j,'ego'] and k['scenario']==seed.loc[j,'scenario']
                assert 0<=k['changed']<=k['alarms']<=k['used']==k['both']<=k['steps']
                if not k['changed']:assert all(k[f]==truth[j,b,'hybrid'][f] for f in cmp),(j,b,m)
            for m in a['reuse']:
                t=truth[j,b,m]
                assert all(a[k]==t[k] for k in cmp),(j,b,m)
            for ref in ['hybrid','field','skipP']:
                r=truth[j,b,ref];limit=min(a['steps'],r['steps'])
                events=lambda o:{p for p,t in o['events'].items() if t<=limit}
                x,y=events(r),events(a)
                pairs.append([b,j,ref,limit,len(x),len(y),len(x-y),len(y-x),a['hit']-r['hit'],a['road']-r['road'],a['goal']-r['goal']])
            alarm.append([b,j,a['steps'],a['used'],a['alarms'],a['changed'],a['delta'],int('skipP' not in a['reuse'])])
        for method in ['hybrid','field','skipP','trigger']:
            frame=pd.DataFrame([truth[j,b,method] for j in jj])
            sa.append([b,method,len(jj),*frame[['hit','road','goal','steps','used','changed','delta']].sum().tolist(),frame.events.map(len).sum(),frame.comp.mean()])
    out=pd.DataFrame(sa,columns='bg method n hit road goal steps used changed delta events_n comfort'.split())
    out.to_csv(D/'trigger16.csv',index=False)
    a=pd.DataFrame(alarm,columns='bg j steps used alarms changed delta differs_skipP'.split())
    a.to_csv(D/'activations16.csv',index=False)
    p=pd.DataFrame(pairs,columns='bg j ref limit before after removed added hit road goal'.split())
    p.to_csv(D/'paired16.csv',index=False)
    tests=[]
    for (b,m),rows in p.groupby(['bg','ref']):
        for var in ('hit','road','goal'):
            x=np.array([truth[j,b,m][var] for j in rows.j])
            y=np.array([truth[j,b,'trigger'][var] for j in rows.j])
            tests.append([b,m,var,len(x),x.sum(),y.sum(),*dif(x,y)])
    pd.DataFrame(tests,columns='bg ref outcome n before after lost gained pp low high p'.split()).to_csv(D/'endpoints16.csv',index=False)
    return out,a,p
if __name__=='__main__':
    out,a,p=compare('pack' in sys.argv)
    print(out.to_string(index=False))
    print(a.groupby('bg').sum())
    print(p.groupby(['bg','ref'])[['before','after','removed','added']].sum())
