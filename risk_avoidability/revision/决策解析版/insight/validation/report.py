"""Count ordered pairs, setting aside repeated contacts between the same cars."""
from pathlib import Path
import sys,os, itertools,json, gzip
import numpy as np, pandas as pd
from scipy.stats import binomtest
base=Path(__file__).resolve().parent
sim=base.parents[1]/'comparison'
sys.path.insert(0,str(sim))
os.chdir(sim)
from analysis import row,read,footprint,shapely
inp=Path(os.environ.get('OUT',base));save=Path(os.environ.get('REPORT',base))
save.mkdir(parents=True,exist_ok=True)
cases=json.loads((base/'cases.json').read_text())
assert len(cases)==32 and all(v!=json.loads((sim/'frozen.json').read_text())[k] for k,v in cases.items())
rows=[]
names=['basiceq','behavioreq','full','reserve','reserveDirect','reserveNoP']
for name,props in cases.items():
    ref=None
    for method,(sub,m) in zip(names,[('agents','basiceq'),('agents','behavioreq'),('agents','full'),('reserve','full'),('reserve','direct'),('reserve','noP')]):
        file=inp/sub/name/(m+'.json.gz')
        data=read(file);log=data['log']
        assert len(log)==136 and data['spec']==props
        if ref is None:ref=log[0]
        for k in ['xyz','v','err']:assert ref[k]==log[0][k]
        z=row(file);p={}
        for f,a,b,_ in sorted(data['collisions']):
            p.setdefault(''.join(sorted([a,b])),f-log[0]['frame'])
        hit=min(p.values(),default=136)
        first=[a for a,j in p.items() if j==hit]
        assert len(first)<=1 and z['contact']==int(hit<136)
        shape=footprint(np.array([l['xyz'] for l in log]),data['boxes'])
        touched=any(shapely.intersects(shape[:,i],shape[:,j]).any()for i,j in itertools.combinations(range(6),2))
        z.update(strategy=method,ego_first=int(any('E'in k for k in first)),peer_first=int(any('E'not in k for k in first)),later=int(any(len(k)==2 and t>hit for k,t in p.items())),events=' '.join('%s=%.2f'%(k,t/20)for k,t in p.items()),bbox=int(touched),outside=int(z['offE_area']>1.e-6))
        rows.append(z)
df=pd.DataFrame(rows)
df.to_csv(save/'records.csv',index=False)
metrics='contact ego_first peer_first later neighbor done strong_brake bbox outside'.split()
t=pd.concat([df,df.assign(family='total')]).groupby(['family','strategy'])[metrics].sum()
t.to_csv(save/'summary.csv')
print(t.to_string())
rng=np.random.default_rng(4102)
indices=np.column_stack([rng.integers(8*i,8*i+8,size=(20000,8))for i in range(4)])
pairs=[]
for ref,m in [(x,y)for x in names for y in ['reserve','full']if x!=y]:
    for col in metrics:
        g=df.pivot(index='scene',columns='strategy',values=col).sort_index()
        d=(g[ref]-g[m]).to_numpy()
        a=(d>0).sum();b=(d<0).sum()
        p=binomtest(a,a+b).pvalue if a+b else 1.
        lo,hi=np.quantile(-d[indices].sum(1),[.025,.975])
        pairs.append(dict(ref=ref,method=m,metric=col,removed=a,added=b,delta=b-a,lower=lo,upper=hi,p=p))
pd.DataFrame(pairs).to_csv(save/'paired.csv',index=False)
print(pd.DataFrame(pairs).query("method=='reserve' and metric in ['contact','peer_first','later','ego_first','done']").to_string(index=False))
