from strong25 import s
from pathlib import Path
import pandas as pd,numpy as np
for tag in ['new','independent']:
 for kind,seed,n,warm in s.suites[tag][:10]:
    z=pd.read_csv(s.output/f'{tag}_{kind}.csv.gz')
    r,t=z[z['mode']=='ref'].set_index('case'),z[z['mode']=='adapt'].set_index('case')
    if (r.hit==t.hit).all():continue
    hit=r.hit!=t.hit
    ix=np.nonzero(hit.values)[0]
    mod,k,env=s.environment(kind,warm)
    d=mod.sample(k,n,seed).iloc[ix]
    env['control17']=s.closure(warm,{})
    x,log=env['simulate'](k,d,'renew17adapt',save=True)
    for i,j in enumerate(ix):
        q=log[(log[:,0]==i)&(log[:,2]!=log[:,3])]
        print(tag,kind,j,'delta',1 if t.hit.loc[j] else -1,'first',q[0].round(3),'future',q[1:,1],flush=True)
