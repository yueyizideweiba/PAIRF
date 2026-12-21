"""Author release, using its original planner factory and supplied parameter files."""
import sys,os,json,fcntl
from pathlib import Path
import pandas as pd
from fast5 import setup
setup()
import audit9
sys.modules['pairs5']=audit9
import public17
B=Path(__file__).parent
for fn in sys.argv[1:]:
    role=fn=='role_cases.csv'
    for j in pd.read_csv(B/fn).j:
        for bg in (['idm','ppo'] if role else ['idm']):
            dest=Path(f'results/{j}_extended_{bg}.json')
            if dest.exists():continue
            with dest.with_suffix('.lock').open('w') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if dest.exists():continue
                models=['hybrid'] if role else ['conditioned_normal','conditioned_caut','conditioned_aggr']
                z={m:public17.trial(j,m,bg) for m in models}
                dest.write_text(json.dumps(z))
                print(j,bg,len(z),flush=True)
