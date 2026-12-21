"""Prepare 9 s maps from nuPlan episodes. Remap track IDs to entity slots to fit C int32."""
from pathlib import Path
from pufferlib.ocean.drive.drive import save_map_binary
import gzip,os,pandas as pd,orjson,hashlib,csv,sys
B=Path(__file__).parent
db=pd.read_csv(B/'nu_cases.csv')
rows=[]
for x in db.itertuples():
    path=Path(f'raw/{x.j}.json.gz')
    backup=path.with_suffix('.archive.gz')
    if not backup.exists():path.rename(backup)
    raw=gzip.decompress(backup.read_bytes())
    assert hashlib.sha256(raw).hexdigest()==x.sha256
    d=orjson.loads(raw)
    assert d['objects'][x.ego]['is_sdc'] and x.valid==1
    if x.valid_actors>128:continue
    for k,q in enumerate(d['objects']):
        rows.append((x.j,k,q['id']))
        q['id']=k
        # The upstream benchmark is 91 steps. Keep its goal interface, clipped to this horizon.
        last=max((t for t in range(91) if q['valid'][t]),default=None)
        if last is not None:q['goalPosition']=q['position'][last]
    dest=Path(f'maps/validation/map_{x.j:06d}.bin')
    save_map_binary(d,str(dest),x.j)
    path.write_bytes(gzip.compress(orjson.dumps(d),1,mtime=0))
    print(x.j,flush=True)
pd.DataFrame(rows,columns=['j','slot','raw_id']).to_csv(B/'nu_ids.csv',index=False)
db.query('valid_actors <=128').to_csv(B/'nu_run.csv',index=False)
