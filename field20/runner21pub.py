"""Run all background conditions on all eligible Waymo records, with paired action-path reuse."""
import numpy as np, json,gzip,os,sys,time,fcntl,traceback
from pathlib import Path
import pandas as pd
from fast5 import setup
setup()
import audit9
sys.modules['pairs5']=audit9
import public17, smart5
D=Path(__file__).parent/'study/x21pub'
def sources():
 for start in range(0,1674,128):
    p=D/f'screen_{start}.csv'
    if p.exists():yield from pd.read_csv(p,dtype={'scenario':str}).query('included').j.tolist()
def go(meth,bgs,workers=1,slot=0):
 if meth=='reference':methods=['hybrid','pdm','ppo','beam','conditioned_aggr','conditioned_normal','conditioned_caut']
 elif meth=='smart':methods=['smart']
 elif meth=='test':
    import policy21pub as q
    methods=q.policies
 elif meth=='audit':
    import online18 as q
    methods=q.policies
 else:raise ValueError()
 for j in sources():
    for bg in bgs:
        f=Path(f'results/{j}_{bg}_{meth}.json')
        if f.exists():continue
        with f.with_suffix('.lock').open('w') as lock:
         try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
         except BlockingIOError:continue
         if f.exists():continue
         v={};tick=time.monotonic()
         for m in methods:
            if m not in v:
                if meth=='reference':r=public17.trial(j,m,bg)
                elif meth=='smart':r=smart5.trial(j,m,bg)
                else:r=q.trial(j,m,bg)
                v[m]=r
                if 'hit' not in r:break
                for k,h in r.get('reuse',{}).items():
                    if k not in v:v[k]=dict(r,method=k,identical=m,**h)
         f.with_suffix('.tmp').write_text(json.dumps(v));f.with_suffix('.tmp').replace(f)
         print(j,bg,meth,round(time.monotonic()-tick,2),len(v),flush=True)
if __name__=='__main__':go(sys.argv[1],sys.argv[2:])
