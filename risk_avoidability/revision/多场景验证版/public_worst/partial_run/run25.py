from pathlib import Path
import os,sys,time,gzip,json,fcntl
from fast5 import setup
setup()
import audit9
sys.modules['pairs5']=audit9
import local25 as q
src=Path(__file__).resolve().parent
v=list(map(json.loads,gzip.open(src.parents[1]/'public'/'records.jsonl.gz','rt')))
v.sort(key=lambda r:(r[0]!=7177,-r[3]['matched']['stats'][1],r[0]))
for j,bg,_,rows in v:
 f=Path('results')/f'{j}.json'
 if f.exists():continue
 with f.with_suffix('.lock').open('w') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    if f.exists():continue
    q.scenario=j;q.choices=[]
    start=time.monotonic()
    m=rows['matched']
    if m['stats'][1]==0:
        r={'reuse_all':True}
    else:
        z=q.trial(j,'worst',bg)
        r={'worst':z}
        if j==7177:r['choices']=q.choices
        if 'matched' in z['reuse']:
            for k in ('steps','hit','road','goal','used','events','close','comp'):
                assert z[k]==m[k],(k,j)
    f.with_suffix('.tmp').write_text(json.dumps(r))
    f.with_suffix('.tmp').replace(f)
    print(j,'mean',m['stats'][1],round(time.monotonic()-start,1),flush=True)
