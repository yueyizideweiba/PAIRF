from pathlib import Path
import os,pandas as pd,numpy as np,hashlib,gzip,json
from pufferlib.ocean.drive.drive import save_map_binary
b,u,p=[Path(os.environ[k]) for k in ('B','U','P')]
a=pd.concat(pd.read_csv(path,dtype={'scenario':str}) for path in sorted(b.glob("screen[0-9].csv"))).sort_values('j')
sub=a.query('h1<=1.5 and ((0<h2<=2) or cross>=0)').copy()
assert sub.j.is_unique and sub.scenario.is_unique
sub.to_csv(b/'chain.csv',index=False)
for j in range(100):
 t=Path(f'maps/validation/map_{j:06d}.bin')
 if not t.exists():t.symlink_to(u/t)
for j,s,h in zip(sub.j,sub.scenario,sub.digest):
    path=Path(f'raw/{j}.json.gz')
    if not path.exists():path.symlink_to((u if j<7712 else p)/path)
    raw=gzip.decompress(path.read_bytes())
    a=json.loads(raw)
    assert hashlib.sha256(raw).hexdigest()==h and a['scenario_id']==s
    dest=Path(f'maps/validation/map_{j:06d}.bin')
    save_map_binary(a,str(dest),j)
print(len(sub),sub.j.min(),sub.j.max())
