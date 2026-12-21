"""Focused recreation of the published trials. No need to retrieve the old screening pool."""
from pathlib import Path
import pandas as pd,requests,orjson,hashlib,os,gzip
from pufferlib.ocean.drive.drive import save_map_binary
from concurrent.futures import ThreadPoolExecutor
B=Path(__file__).parent
ids=set().union(*(set(pd.read_csv(B/n)['j']) for n in ['random.csv','waymo_cases.csv','motorway_cases.csv']))
ids|=set(pd.read_csv(B/'role_cases.csv').parent)
t=pd.read_csv(B/'waymo_sources.csv',dtype={'scenario':str})
t.to_csv('fetch.csv',index=False)
def restore(row):
 path=Path(f'raw/{row.j}.json.gz')
 if path.exists():raw=gzip.decompress(path.read_bytes())
 else:
    r=requests.get('https://huggingface.co/datasets/EMERGE-lab/GPUDrive/resolve/96fdbc298733daca450c42f7fad441d21467a717/'+row.file,timeout=30)
    r.raise_for_status();raw=r.content
    path.write_bytes(gzip.compress(raw,1,mtime=0))
 assert hashlib.sha256(raw).hexdigest()==row.sha256
 d=orjson.loads(raw)
 assert d['scenario_id']==row.scenario
 if row.j in ids:save_map_binary(d,f'maps/validation/map_{row.j:06d}.bin',row.j)
with ThreadPoolExecutor(5) as pool:list(pool.map(restore,t.query('j in @ids').itertuples()))
for i in range(100):
 p=Path(f'maps/validation/map_{i:06d}.bin')
 if not p.exists():p.symlink_to('map_009386.bin')
