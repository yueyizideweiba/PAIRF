"""Action equivalence: share a rollout only when all executed commands, including switches, coincide."""
from fast5 import setup
setup()
from final15c import *
import pandas as pd
offset,stride=map(int,sys.argv[1:3])
ids=pd.read_csv(Path(__file__).parent/'study/nine/screen_2592.csv').query('included').j.to_list()
import fcntl
for ix,(j,bg) in enumerate((j,bg) for j in ids for bg in ('idm','ppo')):
 if ix%stride!=offset: continue
 lock=open(f'checked15/{j}_{bg}.lock','w')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:continue
 for m in policies:
    f=Path(f'checked15/{j}_{m}_{bg}.json')
    if f.exists():
        row=json.loads(f.read_text())
    else:
        row=trial(j,m,bg)
        f.with_suffix('.tmp').write_text(json.dumps(row))
        f.with_suffix('.tmp').rename(f)
    if 'checks' not in row:break
    print(j,bg,m,row['used'],row['changed'],row['delta'],flush=True)
    for same,info in row.get('reuse',{}).items():
        s=Path(f'checked15/{j}_{same}_{bg}.json')
        if not s.exists():
            a=dict(row,method=same,identical=m,**info)
            a.pop('reuse')
            s.with_suffix('.tmp').write_text(json.dumps(a));s.with_suffix('.tmp').rename(s)

