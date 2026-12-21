"""Replay logged policy inputs and counters without CARLA or original Python 3.7."""
import gzip, tarfile, json, hashlib
from pathlib import Path
import numpy as np,pandas as pd
base=Path(__file__).parent
def verify(tag):
    csv=pd.read_csv(base/(tag+'.csv')).set_index(['id','mode'])
    seen=set()
    with tarfile.open(base/(tag+'_logs.tar')) as f:
        for h in f:
            if not h.isfile():continue
            obj=json.loads(gzip.decompress(f.extractfile(h).read()))
            key=(Path(h.name).parent.name,obj['mode'])
            a=csv.loc[key]
            assert key not in seen
            seen.add(key)
            log=obj['log']
            ids=obj['actors']
            assert set(ids.values())==set('EFRT')
            assert len(log)==141 and all(step["frame"]-log[0]["frame"]==i for i,step in enumerate(log))
            assert bool(obj['collisions'])==bool(a.contact)
            assert all(set(ev[1:3])==set('RT') for ev in obj['collisions'])
            assert a.commands==''.join(chr(65+int(2*step['cmd'][0]))for step in log[::6])
            for s in log[::6]:
                d=s["info"];assert d["F"][d["k"]]<=d["F"][d["r"]]
                if d["F"][d["r"]]>.05:assert d["k"]==d["r"]
                if key[1] in ('instant','instant_off','instant_mean'):assert d["k"]==0 or (d["k"]-1)%3==0
    assert seen==set(csv.index)
    print(tag,len(seen),'episodes checked')
for tag in ('grid','alt','instant_mean','external'):verify(tag)
