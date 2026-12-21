from pathlib import Path
import pandas as pd,sys,json,gzip,hashlib,os,time
from screen9 import screen
from pufferlib.ocean.drive.drive import save_map_binary
D=Path(__file__).parent/'study/x21pub'
# Symlink first 100 maps for policy sizing only. All actual trials use explicit map IDs.
for j in range(100):
 p=Path(f'maps/validation/map_{j:06d}.bin')
 if not p.exists():p.symlink_to(Path(os.environ['U'])/'maps/validation'/f'map_{j:06d}.bin')
def make(x):
 if not x.exists():return
 rows=[z.split() for z in x.read_text().splitlines()]
 if any(r[-1]=='-' for r in rows):return
 p=D/x.name.replace('part','screen').replace('txt','csv')
 for i,_,sc,h in rows:
    b=gzip.decompress(Path(f'raw/{i}.json.gz').read_bytes())
    assert hashlib.sha256(b).hexdigest()==h
 tab=pd.DataFrame([screen(int(r[0])) for r in rows],columns='j scenario ego speed moving close distance t other included'.split())
 assert list(tab.scenario)==[r[2] for r in rows]
 for i in tab.query('included').j:
    out=Path(f'maps/validation/map_{i:06d}.bin')
    if not out.exists():
        a=json.load(gzip.open(f'raw/{i}.json.gz'))
        save_map_binary(a,str(out),i)
 print(p.name,tab.included.sum(),flush=True)
 tab.to_csv(p.with_suffix('.tmp'),index=False);p.with_suffix('.tmp').replace(p)
 return True
tasks=list(range(0,1674,128))
for i in range(300):
 for id in tasks[:]:
    if make(D/f'part_{id}.txt'):tasks.remove(id)
 if not tasks:break
 time.sleep(1.)
assert not tasks,tasks
