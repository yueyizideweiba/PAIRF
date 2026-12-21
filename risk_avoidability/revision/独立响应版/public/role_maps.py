"""Role intervention without changing any initial states, actor velocities or roads."""
from pathlib import Path
from pufferlib.ocean.drive.drive import save_map_binary
import orjson,pandas as pd,gzip,hashlib
B=Path(__file__).parent
for q in pd.read_csv(B/'role_cases.csv').itertuples():
 raw=gzip.decompress(Path(f'raw/{q.parent}.json.gz').read_bytes())
 d=orjson.loads(raw)
 assert d['scenario_id']==q.scenario and d['metadata']['sdc_track_index']==q.orig
 d['metadata']['sdc_track_index']=int(q.ego)
 assert d['objects'][int(q.ego)]['valid'][0]
 save_map_binary(d,str(Path('maps/validation')/f'map_{q.j:06d}.bin'),q.j)
 Path(f'raw/{q.j}.json.gz').write_bytes(gzip.compress(orjson.dumps(d),1,mtime=0))
