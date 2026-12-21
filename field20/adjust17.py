import json
from pathlib import Path
for f in ['size.json','word14.json']:
 x=json.loads(Path(f).read_text());w=f.startswith('word')
 for k,dd in [('integrated',({4:.53,5:.29,6:2.33,7:1.63,9:2.18,12:-.4,13:2.21,14:.05,15:1.47} if w else {4:.65,7:1.32,9:2.26,12:.19,13:1.84,14:.22,15:1.55})),('compact',({3:.31,4:.98,9:2.29,10:1.05} if w else {3:.39,4:1.22,9:2.51,10:1.16}))]:
    for i,y in dd.items():x[k][i-1]=y
 Path(f).write_text(json.dumps(x))
