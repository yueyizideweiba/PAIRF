"""Compare an independent full run with the sparse replay of the same episodes."""
from pathlib import Path
import json,gzip
import pandas as pd,numpy as np
h=Path(__file__).resolve().parent
t=pd.read_csv(h/'pairs.csv')
s=pd.read_csv(h.parent/'public_worst/partial_run/paired.csv').set_index('j')
for strategy,prefix in [('matched','m'),('dmax','w')]:
    x=t[t.method==strategy].set_index('j').sort_index()
    for k,other in [('ego','hit'),('goal','goal'),('offroad','road'),('pairs','pairs'),('near','near'),('steps','steps'),('common_t','common_t'),('first_diff','diverge')]:
        right=other if other in ('common_t','diverge') else strategy.replace('dmax','worst')+'_' + other if other=='steps' else prefix+'_'+other
        np.testing.assert_allclose(x[k],s.loc[x.index,right],rtol=0,atol=1e-9)
a=dict(map(json.loads,gzip.open(h/'worst.jsonl.gz','rt')))
b=dict(map(json.loads,gzip.open(h.parent/'public_worst/partial_run/worst.jsonl.gz','rt')))
assert a.keys()==b.keys()==set(s.index)
for j,v in a.items():
    if 'worst' not in b[j]:
        assert v['dmax']['identical']=='matched' and not v['matched']['stats'][1]
        continue
    for field in ('events','used','steps','goal','hit','road','comp','close'):
        assert v['dmax'][field]==b[j]['worst'][field],(j,field)
print('Full rerun agrees with sparse replay on',len(b),'episodes')
