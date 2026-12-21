from pathlib import Path
import gzip,hashlib,json,os
def check(raw=False):
 v=Path(__file__).parent
 def read(n):
  return [l.split() for l in (v/f'input{n}.txt').read_text().splitlines() if len(l.split())==4 and l.split()[0].isdigit() and len(l.split()[-1])==64]
 rows=read(17)
 prev=read(4)+read(5)+read(9)+read(14)+read(15)
 assert len(prev)==5152 and len(rows)==2560
 assert sorted(int(a[0]) for a in rows)==list(range(5152,7712))
 for i in [1,2,3]:
  assert len({a[i] for a in rows})==2560
  assert not {a[i] for a in rows}.intersection(a[i] for a in prev)
 if raw:
  for j,f,k,sig in rows:
   r=gzip.decompress((Path(os.environ['U'])/f'raw/{j}.json.gz').read_bytes())
   assert hashlib.sha256(r).hexdigest()==sig and json.loads(r)['scenario_id']==k
 return dict(new=2560,previous=len(prev),previous_overlap=0,raw_verified=raw)
if __name__=='__main__':print(check(True))
