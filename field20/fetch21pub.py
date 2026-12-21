"""Unused GPUDrive/Waymo segment list. Each bucket is derived solely from the first frame."""
import hashlib,gzip, json, os, requests, concurrent.futures as cf, time, random
from pathlib import Path
import numpy as np
from screen9 import screen
v=Path(__file__).parent; dest=v/'study/x21pub'
sha='96fdbc298733daca450c42f7fad441d21467a717'
ls=json.loads(Path('hf.json').read_text())
assert ls['sha']==sha
files=sorted(r['rfilename'] for r in ls['siblings'] if r['rfilename'].startswith('validation/') and r['rfilename'].endswith('.json'))
rng=random.Random(42851)
dev=[s for s in files if int(s.split('-')[1])<10];test=list(sorted(set(files)-set(dev)))
rng.shuffle(dev);rng.shuffle(test)
fl=test[7680:]
prev=[row.split() for n in (4,5,9,14,15,17) for row in (v/f'input{n}.txt').read_text().splitlines() if len(row.split())==4 and row.split()[0].isdigit() and len(row.split()[3])==64]
assert len(prev)==7712 and len(fl)==1674 and set(fl).isdisjoint(r[1] for r in prev)
ids=set(r[2] for r in prev)
signature=set(r[3] for r in prev)
def work(job):
 i,f=job
 p=Path('raw')/f'{i}.json.gz'
 for n in range(4):
  try:
   if p.exists():raw=gzip.decompress(p.read_bytes())
   else:
    q=requests.get('https://huggingface.co/datasets/EMERGE-lab/GPUDrive/resolve/'+(sha if n%2==0 else 'main')+'/'+f,timeout=18)
    q.raise_for_status();raw=q.content
   a=json.loads(raw);sig=hashlib.sha256(raw).hexdigest()
   assert a['scenario_id'] not in ids and sig not in signature
   if not p.exists():p.write_bytes(gzip.compress(raw,compresslevel=1,mtime=0))
   return i,f,a['scenario_id'],sig
  except Exception as e:msg=str(e);time.sleep(n+1)
 print('FAIL',i,msg,flush=True)
 return i,f,'-','-'
with cf.ThreadPoolExecutor(12) as ex:
 for start in range(0,len(fl),128):
  part=dest/f'part_{start}.txt'
  if part.exists() and all(x.split()[-1]!='-' and Path('raw/'+x.split()[0]+'.json.gz').exists() for x in part.read_text().splitlines()):continue
  rows=list(ex.map(work,enumerate(fl[start:start+128],7712+start)))
  part.with_suffix('.tmp').write_text(''.join(' '.join(map(str,r))+'\n' for r in rows));part.with_suffix('.tmp').replace(part)
  print(start,len(rows),flush=True)
