from pathlib import Path
import gzip,json,collections
from pufferlib.ocean.drive.drive import save_map_binary
p=Path('maps/validation');p.mkdir(exist_ok=True,parents=True)
cnt=collections.Counter()
for file in sorted(Path('raw').glob('*.json.gz')):
 i=int(file.name.split('.')[0]);out=p/f'map_{i:06d}.bin'
 if i<1632:continue
 if out.exists():continue
 a=json.load(gzip.open(file))
 for road in a['roads']:cnt[road['type'],road.get('map_element_id')]+=1
 try:save_map_binary(a,str(out),i)
 except Exception as e:out.unlink(missing_ok=True);print(i,e,flush=True)
print(cnt)
