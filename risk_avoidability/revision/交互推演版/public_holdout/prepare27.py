"""Prepare a held-out set using only first-frame information."""
import pandas as pd, numpy as np, os, hashlib, gzip, json
from pathlib import Path
from pufferlib.ocean.drive.drive import save_map_binary
b,u,v=[Path(os.environ[k]) for k in ('B','U','V')]
prior=v.parent
a=pd.concat(pd.read_csv(path,dtype={'scenario':str}) for path in sorted(prior.glob("screen[0-9].csv"))).sort_values('j')
ids=pd.read_csv(prior/'chain.csv',dtype={'scenario':str}).scenario
tab=pd.read_csv(prior/'cohort.csv.gz',dtype={'scenario':str}).set_index('j')
ids=pd.concat([ids,pd.read_csv(b/'../public/chain.csv',dtype={'scenario':str}).scenario])
sub=a.query('5152<=j<7712 and h1<=3.5 and 0<h2<=3.5 and scenario not in @ids').copy()
assert len(sub)==14 and sub.j.is_unique and sub.scenario.is_unique
assert not tab.loc[sub.j,'included'].any()
assert np.array_equal(tab.loc[sub.j,'sha256'].to_numpy(),sub.digest.to_numpy())
sub['file']=tab.loc[sub.j,'file'].to_numpy()
sub.to_csv(b/'chain.csv',index=False)
for j in range(100):
 t=Path(f'maps/validation/map_{j:06d}.bin')
 if not t.exists():t.symlink_to(u/t)
for j,s,h in zip(sub.j,sub.scenario,sub.digest):
 path=Path(f'raw/{j}.json.gz')
 if not path.exists():path.symlink_to(u/path)
 raw=gzip.decompress(path.read_bytes())
 a=json.loads(raw)
 assert hashlib.sha256(raw).hexdigest()==h and a['scenario_id']==s
 dest=Path(f'maps/validation/map_{j:06d}.bin')
 save_map_binary(a,str(dest),j)
print(len(sub),sub.j.min(),sub.j.max())
