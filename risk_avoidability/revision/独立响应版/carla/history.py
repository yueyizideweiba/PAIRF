"""Extract the six flagged historical ego traces. Does not require a live simulator."""
from pathlib import Path
from collections import defaultdict
import gzip,tarfile,csv,sys,json
root=Path(sys.argv[1])
paths={x['scenario'] for x in csv.DictReader((root/'outside.csv').open())}
result={}
for tag in sorted({s.split('/')[0] for s in paths}):
    with tarfile.open(root/(tag+'.tar')) as src:
        for k in src:
            if k.name not in paths:continue
            z=json.loads(gzip.decompress(src.extractfile(k).read()))
            print(k.name,z['spec']['poses'][0],len(z['log']),z['log'][-1]['pos'][0],z['log'][-1]['err'][0])
            result[k.name]=dict(spec=z['spec'],xyz=[t['xyz'][0] for t in z['log']],s=[t['pos'][0] for t in z['log']],cmd=[[t['cmd'][0],t['gas'][0]] for t in z['log']])
with gzip.open('historical.json.gz','wt') as fh:json.dump(result,fh)
