"""Response shift: conditional stimulus-response gains change only in CARLA."""
import pandas as pd,numpy as np
from pathlib import Path
p=Path(__file__).parent
x=pd.read_csv(p/'external.csv')
assert len(x)==384 and not x.duplicated(['id','mode']).any()
assert x.groupby('id')[['front','rear','tail','v0','v1','v2','v3']].agg(lambda s:s.max()-s.min()).max().max()==0.
t=x[x['mode']=='mean'].set_index('id')
for mode,g in x.groupby('mode'):
    v=g.set_index('id').loc[t.index]
    print(mode, 'contact',v.contact.sum(), 'RT',v.RT.sum(), 'ego',v.ego.sum(), 'cleared vs mean',(v.RT>t.RT).sum(),'new vs mean',(v.RT<t.RT).sum(), 'mean travel',v.travel.mean())
