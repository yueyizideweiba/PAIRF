from pathlib import Path
from pufferlib.ocean.drive.drive import save_map_binary
import orjson,pandas as pd,gzip,hashlib
B=Path(__file__).parent
meta=pd.read_csv(B.parent/'waymo_sources.csv').set_index('j')
for q in pd.read_csv(B/'selected.csv').itertuples():
 raw=gzip.decompress(Path(f'raw/{q.parent}.json.gz').read_bytes())
 assert hashlib.sha256(raw).hexdigest()==meta.loc[q.parent,'sha256']
 d=orjson.loads(raw)
 assert d['scenario_id']==q.scenario and d['metadata']['sdc_track_index']==q.orig
 d['metadata']['sdc_track_index']=int(q.ego)
 assert d['objects'][int(q.ego)]['valid'][0]
 target=Path('maps/validation')/f'map_{q.j:06d}.bin'
 save_map_binary(d,str(target),q.j)
 if q.parent!=q.j:
  Path(f'raw/{q.j}.json.gz').write_bytes(gzip.compress(orjson.dumps(d),1,mtime=0))
for n in range(100):
 dest=target.parent/f'map_{n:06d}.bin'
 if not dest.exists():dest.symlink_to(target.name)
