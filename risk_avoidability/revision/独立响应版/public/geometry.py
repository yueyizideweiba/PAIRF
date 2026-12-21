"""Static lane fingerprints and ego-origin distances for the map-disjoint evaluation."""
from pathlib import Path
import orjson, os, gzip, hashlib, time, numpy as np,sys
def opener(j):
    p=Path('raw')/f'{j}.json.gz'
    if j<7712:p=Path(os.environ['U'])/p
    return p
def lanes(a):
    for row in a['roads']:
        if row['type']=='lane' and len(row['geometry'])>=3 and row.get('map_element_id')!=3:
            yield [(v['x'],v['y'],v.get('z',0)) for v in row['geometry']]
def features(j,raw,a):
    g=list(lanes(a))
    fingerprints=set()
    for l in g:
        if len(l)<5:continue
        pos=tuple(int(round(v*10)) for t in (l[0],l[len(l)//2],l[-1]) for v in t)
        fingerprints.add(hashlib.sha256(str(pos).encode()).hexdigest()[:16])
    e=a['objects'][a['metadata']['sdc_track_index']]['position'][0]
    return dict(j=j,scenario=a['scenario_id'],x=e['x'],y=e['y'],z=e['z'],sha256=hashlib.sha256(raw).hexdigest(),lanes=sorted(fingerprints))
if __name__=='__main__':
 slot,n=map(int,sys.argv[1:])
 with open(f'geom{slot}.jsonl','wb') as f:
    for j in range(2592+slot,9386,n):
        path=opener(j)
        while not path.exists():time.sleep(.7)
        raw=gzip.decompress(path.read_bytes());a=orjson.loads(raw)
        f.write(orjson.dumps(features(j,raw,a))+b'\n')
        if j%250<n: print(j,flush=True)
