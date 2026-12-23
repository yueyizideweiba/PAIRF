import pandas as pd,json,gzip
from pathlib import Path
from read_data import parse,short
root=Path('external')
(root/'tracks').mkdir(exist_ok=True)
labels=[]
for i in [9]:
  entries=json.loads(gzip.decompress((root/f'{i}.catalog.gz').read_bytes()))
  for n in [row[3] for _,_,rows in entries for row in rows if '/meta/' in row[3]]:
    data,m=parse(root/'raw'/n)
    uid=short(m['name'])+('_n' if m['group'].endswith('normal') else '_a')
    data.to_csv(root/'tracks'/(uid+'.csv.gz'),index=False)
    labels.append(dict(uid=uid,**m))
(root/'tracks'/'labels.json').write_text(json.dumps(labels,indent=2))
print(len(labels))
