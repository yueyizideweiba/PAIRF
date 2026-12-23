"""Independent checks of chronology, map partition, coverage and follow-up."""
import gzip
import json
from pathlib import Path
import pandas as pd
import numpy as np
b = Path(__file__).parent
main = pd.read_csv(b/'test.csv')
roles = pd.read_csv(b/'secondary.csv')
assert main.group.value_counts().to_dict() == {'cross':12,'mixed':12,'rear':12}
assert roles.kind.value_counts().to_dict() == {'cross':10,'rear':16}
assert len(set(main.scenario) | set(roles.scenario)) == 62
ids = set(main.j) | set(roles.parent)
w = pd.read_csv(b/'waymo_pool.csv')
exclude = w.selected | w.j.isin(pd.read_csv(b/'role_cases.csv').parent) | w.j.isin(pd.read_csv(b/'motorway_cases.csv').j)
assert w[w.j.isin(ids)].disjoint.all()
assert not set(w.j[exclude]).intersection(ids)
q = {s['j']:s for s in map(json.loads,gzip.open(b/'map_evidence.jsonl.gz')) if s['j']>=9386}
lanes = {h for j in w.j[exclude] for h in q[j]['lanes']}
points = list(w.loc[exclude,['x','y','z']].values)
for j in sorted(ids):
    point = np.array([q[j][ax] for ax in ('x','y','z')])
    assert not lanes.intersection(q[j]['lanes'])
    assert np.linalg.norm(np.array(points)-point,axis=1).min()>75.
    points.append(point)
    lanes.update(q[j]['lanes'])
z = json.load(gzip.open(b/'episodes.json.gz'))
f = json.load(gzip.open(b/'continued_all.json.gz'))
assert len(f) == len({(t['j'],t['bg'],t['method']) for t in f}) == 610
for t in f:
    trial = z[f"{t['j']}_fixed_{t['bg']}"]
    r = trial[t['method']]
    if 'identical' in r:
        r = trial[r['identical']]
    assert t['end'] == r['steps'] <= t['horizon'] <= 90
    for key in ('events','ego','hit','road','goal'):
        assert r[key] == t[key]
    assert t['end'] == len(r['log'])
a = pd.read_csv(b/'summary.csv').query('phase == "fixed" and method == "joint"')
assert tuple(a[['steps','affected','split','changed_drop','changed_direct','changed_ego']].sum().astype(int)) == (5150,181,137,6,4,9)
c = pd.read_csv(b/'contacts.csv').query('phase == "fixed" and method == "joint"')
assert len(c) == 15 and (c.variable>0).sum()==1
print('Passed 62 map checks, 610 command sequence follow-ups and all decision/event counts.')
