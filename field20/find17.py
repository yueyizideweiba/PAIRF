import json,glob
from pathlib import Path
import numpy as np
def close(a,t):
 return {(p,i,j):g for p,i,j,g in a['close'] if p<=t}
for p in sorted(glob.glob('evaluated17/*paired*json')):
 a=json.load(open(p))
 if 'hit' not in a:continue
 q=Path(p.replace('paired','remove'))
 if not q.exists():continue
 r=json.load(open(q))
 if 'remove' in a['reuse']:continue
 t=min(a['steps'],r['steps'])
 e=close(a,t);f=close(r,t)
 s=sorted([(e.get(k,1.5)-f.get(k,1.5),k) for k in set(e)|set(f)])
 print(a['j'],a['bg'],a['ego'],a['steps'],r['steps'],a['hit'],r['hit'],len(e),len(f),s[:1],s[-1:])

