"""Download a separate contiguous block of Waymo validation scenarios in a frozen random order."""
import json,random,hashlib,requests,gzip,concurrent.futures as cf,time,sys,orjson,threading,csv
from pathlib import Path
meta=json.load(open('hf.json'))
assert meta['sha']=='96fdbc298733daca450c42f7fad441d21467a717'
ls=sorted(r['rfilename'] for r in meta['siblings'] if r['rfilename'].startswith('validation/') and r['rfilename'].endswith('.json'))
rng=random.Random(42851)
dev=[s for s in ls if int(s.split('-')[1])<10];test=sorted(set(ls)-set(dev))
rng.shuffle(dev);rng.shuffle(test)
fl=test[6794:]
print(len(ls),len(test),len(fl),fl[:2],flush=True)
Path('raw').mkdir(exist_ok=True)
local=threading.local()
def fetch(t):
 i,f=t;p=Path(f'raw/{i}.json.gz')
 if not hasattr(local,'session'):local.session=requests.Session()
 for n in range(5):
  try:
   if p.exists():raw=gzip.decompress(p.read_bytes())
   else:
    r=local.session.get('https://huggingface.co/datasets/EMERGE-lab/GPUDrive/resolve/'+(meta['sha'] if n%2==0 else 'main')+'/'+f,timeout=14);r.raise_for_status();raw=r.content
   a=orjson.loads(raw)
   if not p.exists():
    part=p.with_suffix('.tmp');part.write_bytes(gzip.compress(raw,compresslevel=1,mtime=0));part.replace(p)
   return i,f,a['scenario_id'],hashlib.sha256(raw).hexdigest()
  except Exception as e:time.sleep(n+1);err=type(e).__name__
 return i,f,'FAIL',err
with open('fetch.csv','w') as h, cf.ThreadPoolExecutor(12) as pool:
 w=csv.writer(h);w.writerow(('j','file','scenario','sha256'))
 for item in pool.map(fetch,enumerate(fl,9386)):
    w.writerow(item);h.flush()
    if item[0]%100==0 or item[-2]=='FAIL':print(*item,flush=True)
