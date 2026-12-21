"""Verify recomputed worst-branch controller across all episodes."""
import gzip,json,sys
from pathlib import Path
root=Path(__file__).resolve().parent
archive=root/'confirmation.jsonl.gz'
data=dict(map(json.loads,gzip.open(root/'worst.jsonl.gz','rt')))
if len(sys.argv)>1:
    with gzip.open(archive,'wt') as out:
        for j in sorted(data):
            d=json.loads((Path(sys.argv[1])/f'{j}_worst_idm.json').read_text())
            print(json.dumps([j,d],separators=(',',':')),file=out)
all_episodes=dict(map(json.loads,gzip.open(archive,'rt')))
assert len(all_episodes)==len(data)==106
divergent=[]
for j,bg,_,v in map(json.loads,gzip.open(root.parents[1]/'public/records.jsonl.gz','rt')):
    d=all_episodes[j]
    for label,ref in [('matched',v['matched']),('dmax',data[j].get('worst',v['matched']))]:
        for k in ['steps','hit','road','goal','used','events','close','comp']:
            assert d[label][k]==ref[k],(j,label,k)
    if 'identical' not in d['dmax']:
        divergent.append(j)
        x=next((i,w['matched'][2],w['dmax'][2]) for i,w in d['dmax']['decisions'] if w['matched'][2]!=w['dmax'][2])
        y=next((i,w['matched'][2],w['worst'][2]) for i,w in data[j]['worst']['decisions'] if w['matched'][2]!=w['worst'][2])
        assert x==y,(j,x,y)
assert divergent==[5245,5926,6541,9104],divergent
print('106 paired runs and 4 first switches agree.')
