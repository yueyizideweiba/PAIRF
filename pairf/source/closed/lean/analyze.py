"""Matched six-car evaluation. Run from closed/ with Python 3.10+.

python -B lean/analyze.py --plan lean/plan.json --logs lean/logs.zip --out lean/results

The plan is a list of {batch,config,scope,methods} with scope dev or test.
Configuration paths are relative to closed/. Input can also be a log directory.
The response window ends strictly before the first impact. All recorded impacts
count for the contact endpoints. Distances are forward progress along the route.
"""
import argparse
import gzip
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile, Path as ZipPath

import numpy as np
import pandas as pd
import shapely
from scipy.stats import binomtest

CLOSED = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CLOSED), str(CLOSED / 'metrics')]
from check import footprint, roads
from joint_audit import NBOOT, SEED, read, lateral, require
from eval import ROAD_TOL, local_road, pedals, first_difference
from common import family

LEGACY = {'joint', 'direct', 'nocap', 'nop'}
KEY = ['batch', 'family', 'scene']
METRICS = ['contact', 'done', 'short', 'ego', 'neighbor', 'strong_brake',
           'lateral', 'both', 'bad_request', 'lat005', 'lat010', 'lat050',
           'combined', 'turn', 'offroad', 'ego_first', 'peer_first', 'later']


def normal(v, h):
    u, w = v[:-h], v[h:]
    mean = (w + u) / 2
    a = (w - u) / (.05 * h)
    return np.max(np.abs(a[:, 0] * mean[:, 1] - a[:, 1] * mean[:, 0])
                  / np.maximum(1e-12, np.linalg.norm(mean, axis=1)))


def episode(path, spec, method, key, cache):
    log, xyz, stop, obs = read(path, spec, method)
    data = json.loads(gzip.decompress(path.read_bytes()))
    pos = np.array([r['pos'][0] for r in log])
    dist = float(pos.max() - pos[0])
    pairs = {}
    for frame, a, b, _ in data['collisions']:
        pair = ''.join(sorted((a, b)))
        pairs[pair] = min(pairs.get(pair, len(log)), frame - log[0]['frame'])
    short = int(not pairs and dist < 45.)
    require(obs['contact'] + obs['done'] + short == 1, f'{path} outcome count')
    require(obs['ego'] + obs['neighbor'] - obs['ego']*obs['neighbor'] == obs['contact'],
            f'{path} overlapping outcomes')
    v = xyz[:stop, 0, 4:6]
    lat = float(lateral(v))
    require(np.isclose(lat, normal(v, 5), atol=1e-9, rtol=1e-12), f'{path} acceleration')
    # Use the historic 10⁻⁶ m² tolerance for numerical slivers on the union.
    # The local clipping rectangle strictly encloses every projected vehicle.
    poly = footprint(xyz[:stop], data['boxes'])
    road = local_road(roads(spec['town']), data, cache)
    gap = shapely.distance(poly[:, :1], poly[:, 1:])
    ego = poly[:, 0]
    missing = ego[~shapely.covers(road, ego)]
    excess = shapely.area(shapely.difference(missing, road)) if len(missing) else np.empty(0)
    outside = excess > ROAD_TOL
    decision_steps = [i for i, r in enumerate(log) if r['info']]
    require(decision_steps == list(range(0, 135, 5)), f'{path} missing or mistimed decisions')
    info = [log[i]['info'] for i in decision_steps if i < stop]
    row = dict(**key, method=method, **obs, pairs='|'.join(sorted(pairs)),
               first_s=stop/20 if pairs else None, short=short,
               first_pairs='|'.join(sorted(p for p, t in pairs.items() if t == stop)),
               both=obs['ego']*obs['neighbor'], distance_m=dist,
               bad_request=int(any(not q['valid'] for q in info)),
               lat_max=lat, lateral=int(lat > 3.5),
               lat005=int(normal(v, 1) > 3.5), lat010=int(normal(v, 2) > 3.5),
               lat050=int(normal(v, 10) > 3.5),
               combined=int(np.linalg.norm(v[5:] - v[:-5], axis=1).max()/.25 > .72*9.81),
               turn=int(any(q['target'] != 0 for q in info)),
               ego_gap_pre=gap.min(), offroad=int(outside.any()), offroad_frames=int(outside.sum()),
               offroad_max_m2=excess.max(initial=0.))
    return row, log, stop, data['boxes']


def difference(key, left, right):
    """Compare executed requests at 20 Hz. Compare physical states before actuation."""
    before, x, t0, boxes0 = left
    after, y, t1, boxes1 = right
    require(boxes0 == boxes1, f"{key} vehicle dimensions changed")
    limit = min(t0, t1, 135)
    first = next((i for i in range(limit)
                  if (x[i]['cmd'][0], x[i]['steer'][0]) != (y[i]['cmd'][0], y[i]['steer'][0])), None)
    actuator = first_difference(pedals(x)[:limit], pedals(y)[:limit])
    stop = actuator + 1 if actuator is not None else min(t0, t1)
    name = f"{key} {before['method']} vs {after['method']}"
    for i in range(stop):
        require(all(x[i][k] == y[i][k] for k in ('xyz', 'pos', 'v', 'err')),
                f'{name} unequal observations at step {i}')
        require(all(x[i][k][1:] == y[i][k][1:] for k in ('cmd', 'steer')),
                f'{name} unequal background control at step {i}')
    if actuator is None:
        require(t0 == t1 and before['first_pairs'] == after['first_pairs'],
                f'{name} unmatched first collision without a prior command change')
    row = dict(**key, ref=before['method'], method=after['method'], changed=int(first is not None),
               first_step=first, first_input_s=first/20 if first is not None else None,
               changed_actuator=int(actuator is not None),
               first_actuator_s=actuator/20 if actuator is not None else None,
               matched_frames=stop)
    for label, a, b in [('removed', before, after), ('added', after, before)]:
        row[label+'_pairs'] = '|'.join(sorted(set(a['pairs'].split('|')) - set(b['pairs'].split('|'))))
    row['replaced'] = int(bool(row['added_pairs'] and row['removed_pairs']))
    for prefix, (stats, log, _, _) in [('before', left), ('after', right)]:
        for k in ('distance_m', 'pairs', 'first_s', 'first_pairs', 'ego', 'neighbor',
                  'contact', 'done', 'strong_brake', 'lat_max', 'turn'):
            row[prefix+'_'+k] = stats[k]
        if first is not None:
            q = log[first - first % 5]['info']
            for k in ('target', 'brake', 'span'):
                row[prefix+'_'+k] = q[k]
            row[prefix+'_cmd'] = log[first]['cmd'][0]
            row[prefix+'_steer'] = log[first]['steer'][0]
            row[prefix+'_frame'] = log[first]['frame']
            row[prefix+'_progress_m'] = log[first]['pos'][0] - log[0]['pos'][0]
    return row


def collect(plan, logs):
    records, changes, batches, seen = [], [], set(), set()
    cache = {}
    for group in plan:
        batch, scope, methods = (group[k] for k in ('batch', 'scope', 'methods'))
        require(scope in ('dev', 'test') and batch not in batches | {'dev', 'test'}, batch)
        batches.add(batch)
        require('lean' in methods and len(set(methods)) == len(methods) > 1, batch+' methods')
        cases = json.loads(Path(group['config']).read_text())
        require(cases, batch+' empty')
        for scene, spec in sorted(cases.items()):
            encoded = json.dumps(spec, sort_keys=True)
            require(encoded not in seen, f'{batch}/{scene} duplicate initial conditions')
            seen.add(encoded)
            key = dict(scope=scope, batch=batch, scene=scene, family=family(scene))
            tracks = {}
            for m in methods:
                root = CLOSED if scope == 'dev' and m in LEGACY else logs
                tracks[m] = episode(root/batch/scene/(m+'.json.gz'), spec, m, key, cache)
                records.append(tracks[m][0])
            for m in methods:
                if m != 'lean':
                    changes.append(difference(key, tracks[m], tracks['lean']))
    return pd.DataFrame(records), pd.DataFrame(changes)


def totals(frame, keys):
    result = frame.groupby(keys, sort=False)[METRICS].sum().reset_index()
    result.insert(len(keys), 'strategy', result.method)
    result.insert(len(keys)+1, 'n', frame.groupby(keys, sort=False).size().to_numpy())
    require((result.contact + result.done + result.short == result.n).all(), 'outcome partition')
    require((result.contact == result.ego + result.neighbor - result.both).all(), 'overlap')
    return result


def paired(frame):
    # Re-sample whole paired starts within each batch and scene family. A method
    # evaluated in fewer batches is compared only on those batches.
    for scope, group in frame.groupby('scope', sort=False):
        methods = group.method.unique()
        active = group[group.method == 'lean'].set_index(KEY).sort_index()
        for m in methods:
            if m == 'lean':
                continue
            base = group[group.method == m].set_index(KEY).sort_index()
            lean = active.loc[base.index]
            require(base.index.is_unique and base.index.equals(lean.index), f'{scope} {m} pairing')
            groups = base.reset_index().groupby(KEY[:2]).indices.values()
            rng = np.random.default_rng(SEED)
            indices = np.hstack([rng.choice(seg, (NBOOT, len(seg))) for seg in groups])
            for metric in METRICS:
                delta = (lean[metric] - base[metric]).to_numpy()
                up, down = int(sum(delta > 0)), int(sum(delta < 0))
                lo, hi = np.quantile(delta[indices].sum(axis=1), [.025, .975])
                yield dict(scope=scope, ref=m, method='lean', metric=metric, n=len(base),
                           reference=base[metric].sum(), target=lean[metric].sum(),
                           removed=down, added=up, delta=up-down, lo=lo, hi=hi,
                           p=binomtest(up, up+down).pvalue if up+down else 1.)


def main(plan, logs, out):
    require(logs.is_dir() or logs.is_file(), str(logs))
    with (ZipFile(logs) if logs.is_file() else nullcontext()) as archive:
        if archive:
            require(len(archive.namelist()) == len(set(archive.namelist())), 'duplicate log paths')
        frame, changes = collect(json.loads(plan.read_text()), ZipPath(archive) if archive else logs)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out/'trials.csv', index=False)
    changes.to_csv(out/'switch.csv', index=False)
    summary = totals(frame, ['scope', 'method'])
    per_batch = totals(frame, ['batch', 'method']).rename(columns={'batch':'scope'})
    pd.concat([summary, per_batch], ignore_index=True).to_csv(out/'totals.csv', index=False)
    totals(frame, ['scope', 'method', 'family']).to_csv(out/'family.csv', index=False)
    pd.DataFrame(paired(frame)).to_csv(out/'paired.csv', index=False)
    by_distance = [dict(scope=s, threshold_m=d, method=m, n=len(g),
                        passed=int(((g.contact == 0) & (g.distance_m >= d)).sum()))
                   for d in [40, 45, 50] for (s, m), g in frame.groupby(['scope', 'method'], sort=False)]
    pd.DataFrame(by_distance).to_csv(out/'distance.csv', index=False)
    print(summary.to_string(index=False))
    print(f'{len(frame)} complete episodes, {len(changes)} matched comparisons. '
          f'Intervals for lean minus reference use {NBOOT} paired resamples stratified by batch and family. '
          'Two-sided exact p values are not adjusted for multiple comparisons.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, default=Path('lean/plan.json'))
    parser.add_argument('--logs', type=Path, default=Path('lean/logs.zip'))
    parser.add_argument('--out', type=Path, default=Path('lean/results'))
    main(**vars(parser.parse_args()))
