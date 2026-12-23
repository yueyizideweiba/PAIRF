import json,sys
from pathlib import Path
from read_data import parse,short
from evaluate import run
import pandas as pd
def prepare():
 Path('tracks').mkdir(exist_ok=True)
 met=[]
 for t in [4,8]:
  cat=json.load(open(str(t)+'.catalog'))
  names=[x[3] for lo,hi,r in cat for x in r if '/meta/' in x[3] and 'accident/' in x[3]]
  for name in names:
   p=Path('raw')/name
   d,m=parse(p)
   uid=short(m['name'])+'_a'
   d.to_csv('tracks/'+uid+'.csv.gz',index=False)
   met.append(dict(uid=uid,archive=t,**m))
 Path('tracks/labels.json').write_text(json.dumps(met,indent=2))
if __name__=='__main__':
 prepare()
