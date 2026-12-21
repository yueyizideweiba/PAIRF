import json,random,hashlib,requests,gzip,concurrent.futures as cf,time
from pathlib import Path
if not Path('hf.json').exists():Path('hf.json').write_bytes(requests.get('https://huggingface.co/api/datasets/EMERGE-lab/GPUDrive/revision/96fdbc298733daca450c42f7fad441d21467a717').content)
ls=json.load(open('hf.json'))
files=sorted(r['rfilename'] for r in ls['siblings'] if r['rfilename'].startswith('validation/') and r['rfilename'].endswith('.json'))
rng=random.Random(42851)
dev=[s for s in files if int(s.split('-')[1])<10];test=list(sorted(set(files)-set(dev)))
rng.shuffle(dev);rng.shuffle(test);fl=test[5120:7680]
print(len(files),len(fl),fl[:2],flush=True)
Path('raw').mkdir(exist_ok=True)
def fetch(t):
 i,f=t;p=Path(f'raw/{i:03d}.json.gz')
 for n in range(3):
  try:
   if p.exists():
    raw=gzip.decompress(p.read_bytes())
   else:
    r=requests.get('https://huggingface.co/datasets/EMERGE-lab/GPUDrive/resolve/'+('main' if n%2==0 else ls['sha'])+'/'+f,timeout=14);r.raise_for_status();raw=r.content
   a=json.loads(raw)
   if not p.exists():p.write_bytes(gzip.compress(raw,compresslevel=2,mtime=0))
   print(i,f,a['scenario_id'],hashlib.sha256(raw).hexdigest(),flush=True);return
  except Exception as e:time.sleep(n+1);err=str(e)
 print(i,f,'FAIL',err,flush=True)
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(fetch,enumerate(fl,5152)))
