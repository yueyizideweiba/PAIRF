"""Paired unseen response test. Input grid fixed before the runs."""
from pathlib import Path
import json,hashlib
cases=json.load(open('demo.json'))
out={}
for k,d in cases.items():
 for j,(shift,lag) in enumerate([(-3.,[7,13]),(-1.,[11,17]),(1.,[7,20]),(3.,[11,22])]):
    g=json.loads(json.dumps(d))
    g['delay']=lag
    for i in ([3] if g['case']=='fork' else [3,4]):g['poses'][i][1]+=shift
    out[k+'_'+str(j)]=g
Path('panel.json').write_text(json.dumps(out,indent=1))
Path('film.json').write_text(json.dumps({'left_lin':cases['left_lin']},indent=1))
