"""Run budget fallback only if branch can change actions relative to the indexed reference.
When two policies propose identical indices at every executed PDM step the entire replay is identical by induction."""
import sys,json,gzip,inspect
from fast5 import setup
setup()
import audit9
sys.modules['pairs5']=audit9
import online18,guard17
from pathlib import Path
d=Path(__file__).parent/'study/x17'
src=inspect.getsource(guard17.rank)
line="    if 'solo' in mode:k=r"
assert src.count(line)==1
exec(src.replace(line,line+"\n    k=np.where(F[i,r]>.05,r,k)"),vars(guard17))
def main(worker,workers):
 records=[json.loads(row) for row in gzip.open(d/'all18.jsonl.gz','rt')]
 jobs=[(j,bg,v) for j,bg,v in records if any(any(q[m][2]!=q['ego'][2] for i,q in v[m]['decisions']) for m in ('aligned','remove'))]
 assert all(b!='smart' for _,b,_ in jobs)
 for j,bg,v in jobs[worker::workers]:
    out=d/f'fallback_{j}_{bg}.json'
    if out.exists():continue
    got={}
    for m in ('aligned','remove'):
        row=online18.trial(j,m,bg)
        assert row['scenario']==v[m]['scenario']
        got[m]=row
    out.write_text(json.dumps(got))
    print(j,bg,flush=True)
if __name__=='__main__':main(*map(int,sys.argv[1:]))

