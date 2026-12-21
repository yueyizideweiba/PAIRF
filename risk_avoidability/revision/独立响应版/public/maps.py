"""Compile simulator binaries using the reference data loader."""
from pathlib import Path
import os,pandas as pd,json,gzip,hashlib,sys
from pufferlib.ocean.drive.drive import save_map_binary
d,u=map(Path,(os.environ['B'],os.environ['U']))
for i in range(100):
    p=Path('maps/validation')/f'map_{i:06d}.bin'
    if not p.exists():p.symlink_to(u/p)
for j in pd.read_csv(d/sys.argv[1]).j:
    p=Path('maps/validation')/f'map_{j:06d}.bin'
    raw=gzip.decompress(Path(f'raw/{j}.json.gz').read_bytes())
    h=pd.read_csv('fetch.csv').set_index('j').loc[j]
    assert hashlib.sha256(raw).hexdigest()==h.sha256
    a=json.loads(raw)
    assert a['scenario_id']==h.scenario
    if not p.exists():save_map_binary(a,str(p),j)
    print(j,flush=True)
