"""Audit the main prefiltered set and compare each retained time with the reporting data."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
out=Path(__file__).resolve().parent
pkg=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else out.parent
a=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else Path.cwd()
c=[u for f in sorted((a/'revision/paper/cache/coherent').glob('*.json')) for u in json.loads(f.read_text())['cases']]
k={(v['dataset'],v['recording'],v['ego'],v['start']):v for p in sorted((a/'runs/benchmark').glob('clean_*.json')) for v in json.loads(p.read_text())['all']}
assert len(c)==168 and len(k)==175
info=[];observed=[]
for u in c:
 key=u['dataset'],u['recording'],u['ego'],u['start']
 candidate=k[key]
 rows=u['rows'];sampled=np.array([t['frame'] for t in rows])
 assert candidate['frames']==250 and np.all((sampled-u['start'])%2==0)
 retained=[s for s in rows if s['complete']]
 assert all(0<len(s['ids'])<=5 for s in retained)
 info.append(dict(ds=key[0],r=key[1],ego=key[2],start=key[3],window_frames=candidate['frames'],sampled=len(rows),complete=len(retained),geo_score=candidate['geo_score']))
 observed.extend((key[0],key[1],key[2],s['frame']) for s in retained)
z=pd.DataFrame(info);z.to_csv(out/'windows.csv',index=False)
t=pd.read_csv(pkg/'predict/ranking.csv.gz').query("group=='primary'")
assert z.sampled.sum()==20804 and z.complete.sum()==13125
assert len(observed)==len(set(observed))==len(t) and set(observed)==set(map(tuple,t[['ds','r','e','f']].values))
print(z.groupby('ds').agg(recordings=('r','nunique'),windows=('r','size'),sampled=('sampled','sum'),complete=('complete','sum')).to_string())
