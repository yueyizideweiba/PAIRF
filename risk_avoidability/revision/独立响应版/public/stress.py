"""Additional PPO-background comparison. Same policies. Original author Hybrid as control."""
import pandas as pd,json,fcntl,sys
from pathlib import Path
from fast5 import setup
setup()
import audit9
sys.modules['pairs5']=audit9
import public17,adapt
B=Path(__file__).parent
for file in ['nu_cases.csv','waymo_cases.csv']:
 rows=pd.read_csv(B/file)
 for j in rows.query('selected').j:
    f=Path('results')/f'{j}_stress_ppo.json'
    if f.exists():continue
    with f.with_suffix('.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:continue
        if f.exists():continue
        z={'hybrid':public17.trial(j,'hybrid','ppo')}
        for m in adapt.policies:
            if m in z:continue
            d=adapt.trial(j,m,'ppo');z[m]=d
            for k,h in d.get('reuse',{}).items():
                if k not in z:z[k]=dict(d,method=k,identical=m,**h)
        f.with_suffix('.tmp').write_text(json.dumps(z))
        f.with_suffix('.tmp').replace(f)
        print(j,len(z),flush=True)
