from execute import trial
import json
from pathlib import Path
r=[]
for j,bg,x in [(15032,'idm',23),(15018,'ppo',10)]:
 a=trial(j,bg,'pairwise')
 z=a['log'][x]
 assert 'drop' in z['other']
 r.append(dict(j=j,bg=bg,**z))
 print(r[-1],flush=True)
Path('precision.json').write_text(json.dumps(r,indent=2))
