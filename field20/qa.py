import traceback,json
from pathlib import Path
import pymupdf
from verify import paper,base
import sys
f=Path(sys.argv[1]) if len(sys.argv)>1 else None
res={}
for name in ('integrated','original','pairf'):
 if f:
    with pymupdf.open(f/(name+'.pdf')) as d:
        print(name,len(d),[(n+1,len(p.get_text()),round(max((b[3] for b in p.get_text('blocks') if b[3]<812),default=0))) for n,p in enumerate(d)])
 try:
    res[name]=paper(name,f);print(name,res[name])
 except Exception:traceback.print_exc()
if len(res)<3: raise SystemExit(1)
(base/'paper_checks.json').write_text(json.dumps(res,indent=2))
