"""Closed-loop runs, equal initial slots and deterministic random stream. Never select records on outcomes."""
import numpy as np,pandas as pd, os,sys,json,time,fcntl
from pathlib import Path
from fast5 import setup
setup()
import audit9
sys.modules['pairs5']=audit9
import public17
B=Path(__file__).parent
task=sys.argv[1]
if task=="all": methods=['hybrid','ppo','pdm','beam']
elif task=='native': methods=['hybrid','ppo','pdm','conditioned_aggr','conditioned_normal','conditioned_caut']
elif task=='extra': methods=['conditioned_caut','conditioned_normal','conditioned_aggr']
else:
 import adapt as q
 methods=q.policies
for j in pd.read_csv(B/os.getenv("LIST","waymo_cases.csv")).j:
 for bg in sys.argv[2:]:
    f=Path('results')/f'{j}_{task}_{bg}.json'
    if f.exists():continue
    with f.with_suffix('.lock').open('w') as lock:
      try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
      except BlockingIOError:continue
      if f.exists():continue
      t=time.monotonic()
      batch={}
      for m in methods:
        if m in batch:continue
        d=(public17.trial if task in ['all','extra','native'] else q.trial)(j,m,bg)
        batch[m]=d
        if 'hit' not in d:break
        for k,h in d.get('reuse',{}).items():
            if k not in batch and k in methods: batch[k]=dict(d,method=k,identical=m,**h)
      f.with_suffix('.tmp').write_text(json.dumps(batch))
      f.with_suffix('.tmp').replace(f)
      print(j,bg,task,len(batch),round(time.monotonic()-t,1),flush=True)
