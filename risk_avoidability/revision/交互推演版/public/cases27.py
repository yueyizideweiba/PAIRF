"""Restore the prior five incident files by content hash, plus 7177."""
import os,json,gzip,hashlib,requests,pandas as pd
from pathlib import Path
from pufferlib.ocean.drive.drive import save_map_binary
prior=Path(os.environ['V']).parent
maps=pd.read_csv(prior/'maps.csv',dtype={'scenario':str}).set_index('j')
incidents=pd.read_csv(prior/'incidents.csv')
for j in incidents.query("logged_contact==1").j:
 path=Path(f'raw/{j}.json.gz')
 local=Path(os.environ['U'])/path
 spec=maps.loc[j]
 if not path.exists() and local.exists():path.symlink_to(local)
 if not path.exists():
  for ref in ('96fdbc298733daca450c42f7fad441d21467a717','main'):
   try:
    r=requests.get('https://huggingface.co/datasets/EMERGE-lab/GPUDrive/resolve/'+ref+'/'+spec.iloc[1],timeout=20)
    r.raise_for_status()
    assert hashlib.sha256(r.content).hexdigest()==spec.iloc[2]
    path.write_bytes(gzip.compress(r.content))
    break
   except Exception as ex:print(j,ref,ex,flush=True)
 if not path.exists():raise FileNotFoundError(path)
 raw=gzip.decompress(path.read_bytes())
 a=json.loads(raw);assert hashlib.sha256(raw).hexdigest()==spec.iloc[2] and a['scenario_id']==spec.scenario
 save_map_binary(a,f'maps/validation/map_{j:06d}.bin',j)
 print(j,'verified',flush=True)
