import json,numpy as np,sys,os
from pathlib import Path
src=(Path(os.environ['ROOT'])/'closed')
sys.path.insert(0,str(src))
data={}
for i,seed in enumerate([2601357,2601358,2601359],1):
 code=(src/'generate.py').read_text().replace('617201',str(seed)).replace("save('cases',o)","")
 ns={};exec(compile(code,'generate.py','exec'),ns)
 for k,v in ns['o'].items():data['fresh%d_'%i+k]=v
assert len(data)==96
seen=[json.dumps(a,sort_keys=True) for z in ['all','grid'] for a in json.load(open(z+'.json')).values()]
seen.extend(json.dumps(a,sort_keys=True) for a in data.values())
assert len(set(seen))==len(seen)
Path('fresh.json').write_text(json.dumps(data,indent=2))
