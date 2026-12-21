"""Which indistinguishable decisions become separable under a response average?"""
import numpy as np, pandas as pd, tarfile,json,gzip
from pathlib import Path
p=Path(__file__).parent
out=[]
with tarfile.open(p/'alt_logs.tar') as f:
    logs={}
    for m in f:
        if not m.isfile():continue
        n=Path(m.name).parent.name
        obj=json.loads(gzip.decompress(f.extractfile(m).read()))
        if obj['mode'] in ('mean','bg'):
            logs[n,obj['mode']]=obj
    for k in sorted(set(k[0] for k in logs)):
        x,y=logs[k,'mean'],logs[k,'bg']
        c=dict(id=k,mean=int(bool(x['collisions'])),tail=int(bool(y['collisions'])),change=-1)
        for i,(u,v) in enumerate(zip(x['log'],y['log'])):
            if u['cmd'][0]==v['cmd'][0]:continue
            assert np.allclose(u['x'],v['x'],atol=1e-3) and np.allclose(u['v'],v['v'],atol=1e-3)
            d,f=v['info'],u['info'];a,b=d['k'],f['k']
            c.update(change=i,tail_old=d['P'][a],tail_new=d['P'][b],mean_old=f['P'][a],mean_new=f['P'][b],tie=int(d['P'][a]>=1 and d['P'][b]>=1))
            break
        out.append(c)
s=pd.DataFrame(out)
s.to_csv(p/'diagnosis.csv',index=False)
print(s.groupby(['tail','mean'])['tie'].agg(['size','count','sum']))
