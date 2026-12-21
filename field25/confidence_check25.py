from strong25 import s
from experiments.solver.pairf_history import follower_evidence
import numpy as np
import pandas as pd
for tag in ['new','independent']:
 counts=[]
 for kind,seed,n,warm in s.suites[tag]:
    generator,k,env=s.environment(kind,warm)
    d=generator.sample(k,n,seed)
    params=s.trial17.S(**{name:values.to_numpy() for name,values in d.items()})
    _,hist,_=s.warmup(params,env['law'])
    y=np.stack(hist,axis=1)
    for t in (1,5,10,20,30,41):
        r=follower_evidence(y[:,:t])
        assert np.array_equal(s.prev.compatible(y[:,:t]),r.accepted)
    counts.append([tag,kind,len(y),r.accepted.sum()])
 print(tag,np.array(counts,dtype=object)[:,2:].sum(0))
