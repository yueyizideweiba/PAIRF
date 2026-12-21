"""Additional ablations under responsive SMART traffic, same 64 scenes as traffic17."""
from traffic17 import ids,D
import json,sys
from fast5 import setup
setup()
import audit9
sys.modules['pairs5']=audit9
import online18,smart5
online18.newenv=smart5.newenv
for j in ids()[int(sys.argv[1])::int(sys.argv[2])]:
 p=D/f'smart18_{j}.json'
 if p.exists():continue
 cache={}
 for m in online18.policies:
    if m not in cache:
        v=online18.trial(j,m,'smart')
        cache[m]=v
        for k,h in v.get('reuse',{}).items():
            if k not in cache:cache[k]=dict(v,method=k,identical=m,**h)
 old=json.loads((D/f'traffic_{j}.json').read_text())
 for k in ('steps','hit','road','goal','events'):assert cache['bypass'][k]==old['hybrid'][k],(j,k)
 p.write_text(json.dumps(cache))
 print(j,flush=True)

