"""Compare action-dependent neighborhood only, with both aggregation rules, at equal rollouts."""
import inspect,json,gzip,sys,os
from pathlib import Path
import pandas as pd
from fast5 import setup
setup()
import audit9
sys.modules['pairs5']=audit9
import policy21pub as q, smart5
from traffic21pub import subset
from summary21pub import records
def sources():return records().index.tolist()
from policy21pub import *
policies=['matched','active','mean','without','ego','bypass']
s=inspect.getsource(q.select21)
s=s.replace(' active=int(act.any())',' D=np.maximum(0,bg-bg[:,h:h+1,:])*act[:,None,:]\n L=D.max((0,2));U=D.max(2).mean(0)\n active=int(act.any())')
s=s.replace(' b=a;c=a',' b=a;c=a;g=a;t=a').replace('    c=int(np.where(ok,f+cost+N,np.inf).argmin())','    c=int(np.where(ok,f+cost+N,np.inf).argmin())\n    g=int(np.where(ok,f+cost+N+L,np.inf).argmin())\n    t=int(np.where(ok,f+cost+N+U,np.inf).argmin())')
s=s.replace('zip(policies,[b,c,a,z])','zip(policies,[b,g,t,c,a,z])')
assert 't=int(np.where' in s
exec(s,globals());exec(q.code,globals());exec(q.trialcode,globals())
slot,n=map(int,sys.argv[1:])
D=Path(__file__).parent/'study/x21pub'
for bg in ['idm','ppo','smart']:
 if bg=='smart':newenv=smart5.newenv
 rows=[]
 dst=D/f'compare23_{bg}_{slot}.jsonl.gz'
 if dst.exists():continue
 for j in (subset() if bg=='smart' else list(sources()))[slot::n]:
    v={}
    for method in ['matched','active','mean']:
        if method in v:continue
        r=trial(j,method,bg)
        v[method]=r
        if 'hit' not in r:break
        for k,h in r['reuse'].items():
            if k not in v:v[k]=dict(r,method=k,identical=method,**h)
    rows.append([j,bg,v])
    print(j,bg,len(v),flush=True)
 with gzip.open(dst,'wt') as z:
    for item in rows:z.write(json.dumps(item)+'\n')
