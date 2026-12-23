"""Common post-control follow-up for the matched policies."""
from pathlib import Path
import os,json,gzip,sys,fcntl
import followup
root=Path(__file__).resolve().parent
new=Path('results')
for p in sorted(new.glob('*_matched_*.json')):
 j,stage,bg=p.stem.split('_')
 dest=p.with_name(p.name.replace('_matched_','_extended_'))
 if dest.exists():continue
 with dest.with_suffix('.lock').open('w') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:continue
  if dest.exists():continue
  m=json.loads(p.read_text())
  rows={}
  for method,z in m.items():
   if 'identical' in z: continue
   rows[method]=followup.execute(z)
  dest.with_suffix('.tmp').write_text(json.dumps(rows))
  dest.with_suffix('.tmp').replace(dest)
  print(dest.name,flush=True)
