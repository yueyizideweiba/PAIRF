"""Rebuild all overlap and primary cohort checks without closed-loop outcomes."""
from pathlib import Path
import json,gzip,numpy as np,pandas as pd
from scipy.spatial import cKDTree
b=Path(__file__).parent
g=pd.DataFrame(json.loads(r) for r in gzip.open(b/'map_evidence.jsonl.gz'))
s=pd.read_csv(b/'waymo_pool.csv')
nu=pd.read_csv(b/'nu_pool.csv')
p=set(pd.read_csv(b/'previous.csv').scenario)
old=g[g.j<9386]
assert len(g)==9354 and len(old)==6794 and old.scenario.is_unique
assert g.iloc[6794:].sha256.tolist()==old.iloc[-2560:].sha256.tolist()
assert s.scenario.tolist()==g.iloc[6794:].scenario.tolist()
earlier=old[(old.j<5152)|old.scenario.isin(p)|old.scenario.isin(s.query('random').scenario)]
all_lanes=set(t for l in earlier.lanes for t in l)
near=cKDTree(earlier[['x','y','z']]).query(s[['x','y','z']])[0]
np.testing.assert_allclose(near,s.near,atol=1e-8)
v=g.iloc[-len(s):].copy();v.index=s.index
assert all(len(all_lanes.intersection(l))==k for l,k in zip(v.lanes,s.overlap))
assert ((~s.past&~s.random&(s.overlap==0)&(s.near>75)&v.lanes.apply(bool))==s.disjoint).all()
chosen=v[s.selected]
checked=set()
for row in chosen.itertuples():
 assert not checked.intersection(row.lanes) and not all_lanes.intersection(row.lanes)
 checked.update(row.lanes)
assert cKDTree(chosen[['x','y','z']]).query(chosen[['x','y','z']],k=2)[0][:,1].min()>75
assert len(chosen)==42
assert not set(nu.query('random').log)&set(nu.query('selected').log)
assert nu.query('selected').log.nunique()==sum(nu.selected)==27
assert not set(nu.scenario)&set(g.scenario)
assert len(set(g.scenario))==6794
print('First frame and static map tests passed.')
print('Waymo earlier/old exclusion/unscreened/prior among unscreened/remaining/held out/moving/eligible/selected:',len(earlier),s.past.sum(),s.random.sum(),sum(s.random & s.past),sum(~s.past&~s.random),s.disjoint.sum(),sum(s.disjoint&s.kind.notna()),sum(s.disjoint&s.kind.notna()&(s.kind!='other')),s.selected.sum())
print('nuPlan n/unscreened/within cap/moving/eligible/additional after cap/selected:',len(nu),sum(nu.random),sum(nu.random&(nu.valid_actors<=128)),sum(nu.kind.notna()),sum(nu.kind.notna()&(nu.kind!='other')),sum(~nu.random & (nu.valid_actors<=128) & nu.kind.notna() & (nu.kind!='other')),nu.selected.sum())
