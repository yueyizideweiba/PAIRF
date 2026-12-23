"""Recompute matched CARLA outcomes from raw collision sensors and 3-D vehicle poses."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shapely as sh
from scipy.spatial.transform import Rotation
from scipy.stats import binomtest

from common import (HERE, HZ, HIST, LABELS, Runs, bootstrap, case_list, check, family,
                    first_events, load_sources)

ROAD_TOL = 1e-6
BINARY = ['contact', 'ego', 'neighbor', 'static', 'ego_first', 'peer_first', 'simultaneous',
          'later', 'done', 'strong_brake', 'bbox', 'outside', 'any_outside', 'ex', 'ey']


def road_union(path):
    """Reproduce the historic 8.5 cm extension at strip ends, no side buffer."""
    strips = []
    with np.load(path) as archive:
        for vertices in archive.values():
            a = vertices.astype(float, copy=True)
            ends = a.reshape(2, -1, 2)
            left, right = ends[0], ends[1, ::-1]
            for edge, adjacent in [(0, 1), (-1, -2)]:
                d = left[edge] + right[edge] - left[adjacent] - right[adjacent]
                change = .085 * d / max(np.linalg.norm(d), 1e-9)
                left[edge] += change
                right[edge] += change
            strips.append(sh.Polygon(a).buffer(0))
    u = sh.union_all(strips)
    sh.prepare(u)
    return u


def local_road(road, z, cache):
    # Intersect with an enclosing box to limit geometric work on the full town.
    # All projected corners lie strictly inside the box. No vehicle is clipped.
    pos = np.array([t['xyz'] for t in z['log']])[:, :, :2]
    boxes = np.asarray(z['boxes'])
    radius = np.linalg.norm(abs(boxes[:, :3]) + boxes[:, 3:], axis=-1).max() + .5
    bounds = (*np.floor((pos.min((0, 1)) - radius) / 100) * 100,
              *np.ceil((pos.max((0, 1)) + radius) / 100) * 100)
    key = (z['spec']['town'], bounds)
    if key not in cache:
        region = sh.intersection(road, sh.box(*bounds))
        sh.prepare(region)
        cache[key] = region
    return cache[key]


def footprint(x, boxes):
    # Rotating the bounding box center as well as the eight corners matters on slopes.
    matrix = Rotation.from_euler('ZYX', x[..., [3, 6, 7]].reshape(-1, 3) * [1, -1, -1],
                                 degrees=True).as_matrix().reshape(*x.shape[:2], 3, 3)
    signs = np.indices((2, 2, 2)).reshape(3, 8).T * 2 - 1
    offsets = boxes[:, None, :3] + signs[None] * boxes[:, None, 3:]
    world = x[..., None, :3] + np.einsum('tnij,nkj->tnki', matrix, offsets)
    return sh.convex_hull(sh.multipoints(world[..., :2]))


def pedals(log):
    """Actuator, not nominal-request differences, excluding last unobserved tick."""
    data = []
    for a in log[:-1]:
        ext = a.get('external')
        if ext:
            row = [ext['brake'], ext['throttle'], ext['steer']]
        else:
            val = a['cmd'][0]
            row = [np.clip(-.19 * val, 0., 1.), max(.18 * val, 0.), a['steer'][0]]
        data.append(row)
    return np.array(data, dtype=np.float32)


def compare_initial(z, ref, label):
    check(z['boxes'] == ref['boxes'], label + ' vehicle box mismatch')
    for field in ['xyz', 'pos', 'v', 'err']:
        a, b = z['log'][0][field], ref['log'][0][field]
        check(a == b, label + ' different initial ' + field)


def first_difference(a, b):
    v = np.flatnonzero((a != b).reshape(len(a), -1).any(axis=1))
    return int(v[0]) if len(v) else None


def seconds(x):
    return x / HZ if x is not None else None


def switch(scene, ref, method, a, b):
    lhs, rhs = first_events(a), first_events(b)
    cutoff = min([len(a['log'])] + list(lhs.values()) + list(rhs.values()))
    delta = first_difference(pedals(a['log']), pedals(b['log']))
    states = [np.asarray([x['xyz'] for x in z['log']]) for z in (a, b)]
    other = first_difference(*(q[:, 1:] for q in states))
    ego = first_difference(*(q[:, :1] for q in states))
    changed = delta is not None and delta < cutoff
    early = any(t is not None and t < cutoff and (delta is None or delta >= t)
                for t in (ego, other))
    return dict(scene=scene, family=family(scene), ref=ref, method=method,
                initial_match=1, first_actuator=seconds(delta), changed_before_hit=int(changed),
                first_ego=seconds(ego), first_peer=seconds(other), unexplained_state=int(early),
                removed_pairs='|'.join(sorted(lhs.keys() - rhs.keys())),
                added_pairs='|'.join(sorted(rhs.keys() - lhs.keys())),
                replaced=int(bool(lhs.keys() - rhs.keys()) and bool(rhs.keys() - lhs.keys())))


def metrics(scene, method, z, road, digest):
    logs = z['log']
    events = first_events(z)
    n = len(logs)
    first = min(events.values(), default=n)
    through = min(n, first + 1)
    struck = sorted(k for k, f in events.items() if f == first)
    ego_first = int(any('E' in p for p in struck))
    peer_first = int(any('E' not in p and len(p) == 2 for p in struck))
    xyz = np.array([a['xyz'] for a in logs])
    check(xyz.shape == (n, 6, 8) and np.isfinite(xyz).all(), scene + ' pose invalid')
    poly = footprint(xyz, np.asarray(z['boxes']))
    test = poly[:through]
    failed = ~sh.covers(road, test)
    ext = np.zeros(failed.shape)
    if failed.any():
        ext[failed] = sh.area(sh.difference(test[failed], road))
    progress = np.array([v['pos'][0] for v in logs]) - logs[0]['pos'][0]
    at45 = np.flatnonzero(progress[:through] >= 45)
    speed = np.array([v['v'][0] for v in logs[:first]])
    peak = np.max((speed[:-10] - speed[10:]) * 2, initial=0.)
    pieces = []
    for i, j in combinations(range(6), 2):
        name = ''.join(sorted((LABELS[i], LABELS[j])))
        distance = sh.distance(poly[:, i], poly[:, j])
        frame = events.get(name)
        pieces.append(dict(scene=scene, family=family(scene), strategy=method, pair=name,
                           ego=int(i == 0), sensor=int(frame is not None), first=seconds(frame),
                           first_pair=int(frame == first), later=int(frame is not None and frame > first),
                           gap_min=distance.min(), gap_pre=distance[:first].min(),
                           bbox=int(np.min(distance) == 0.0)))
    positions = np.array([p['err'][0] for p in logs[:through]])
    row = dict(scene=scene, family=family(scene), strategy=method, mode=z['mode'],
               town=z['spec']['town'], law=z['spec']['law'], frames=n, sha256=digest,
               contact=int(bool(events)), ego=int(any('E' in k for k in events)),
               neighbor=int(any('E' not in k and len(k) == 2 for k in events)),
               static=int(any(len(k) > 2 for k in events)),
               ex=int('EX' in events), ey=int('EY' in events),
               ego_first=ego_first, peer_first=peer_first, simultaneous=ego_first * peer_first,
               later=int(any(len(k) == 2 and t > first for k, t in events.items())),
               first=seconds(first) if events else None, initial='|'.join(struck),
               pairs='|'.join(sorted(events)),
               events=' '.join(f'{k}={seconds(t):.2f}' for k, t in sorted(events.items(), key=lambda a: a[1])),
               done=int(not events and len(at45) > 0), passage=seconds(at45[0]) if len(at45) else None,
               distance=round(progress[-1], 3), strong_brake=int(peak >= 4), peak=round(peak, 3),
               min_gap=round(min(p['gap_min'] for p in pieces), 4),
               ego_gap=round(min(p['gap_min'] for p in pieces if p['ego']), 4),
               ego_gap_pre=min(p['gap_pre'] for p in pieces if p['ego']),
               lateral=round(positions[np.abs(positions).argmax()], 4),
               bbox=max(p['bbox'] for p in pieces), outside=int(ext[:, 0].max() > ROAD_TOL),
               any_outside=int(ext.max() > ROAD_TOL), offE_area=round(ext[:, 0].max(), 12),
               offAny_area=round(ext.max(), 12))
    return row, pieces


def paired(df, targets):
    keys = sorted(set(df.scene))
    idx = bootstrap(keys)
    results = []
    for target in targets:
        refmat = df[df.strategy == target].set_index('scene').loc[keys, BINARY]
        for name, group in df.groupby('strategy'):
            if name == target:
                continue
            before = group.set_index('scene').loc[keys, BINARY]
            for k in BINARY:
                delta = (refmat[k] - before[k]).to_numpy()
                x, y = (delta < 0).sum(), (delta > 0).sum()
                lo, hi = np.quantile(delta[idx].sum(1), [.025, .975])
                results.append(dict(ref=name, method=target, metric=k, n=len(keys),
                                    baseline=int(before[k].sum()), target=int(refmat[k].sum()),
                                    removed=x, added=y, delta=y-x, lower=lo, upper=hi,
                                    p=binomtest(x, x + y).pvalue if x + y else 1.))
    return results


def evaluate(args):
    cases = case_list(args.cases, args.names)
    sources = load_sources(args.runs, args.modes, args.history, args.older)
    targets = args.target or [next(iter(sources))]
    check(set(targets) <= set(sources), 'Target not among strategies')
    towns = {sp['town'] for sp in cases.values()}
    maps = {k: road_union(args.maps / (k + '_lanes.npz')) for k in sorted(towns)}
    rows, contacts, transitions = [], [], []
    cache = {}
    with Runs(sources) as reader:
        for scene, spec in cases.items():
            logs = {}
            for m in sources:
                z, digest = reader.read(scene, m, spec)
                if logs:
                    compare_initial(z, next(iter(logs.values())), scene + '/' + m)
                logs[m] = z
                submap = local_road(maps[spec['town']], z, cache)
                r, pairs = metrics(scene, m, z, submap, digest)
                rows.append(r)
                contacts.extend(pairs)
            for target in targets:
                transitions += [switch(scene, m, target, x, logs[target]) for m, x in logs.items() if m != target]
    df = pd.DataFrame(rows)
    pairs = pd.DataFrame(contacts)
    counts = pd.concat([df, df.assign(family='total')]).groupby(['family', 'strategy'])
    totals = counts[BINARY].sum()
    totals.insert(0, 'n', counts.size())
    totals['median_pre_gap'] = counts.ego_gap_pre.median()
    by_pair = pd.concat([pairs, pairs.assign(family='total')]).groupby(
        ['family', 'strategy', 'pair'])[['sensor', 'first_pair', 'later', 'bbox']].sum()
    args.out.mkdir(exist_ok=True, parents=True)
    for path, data in [('records', df), ('summary', totals.reset_index()),
                       ('vehicle_pairs', pairs), ('pair_summary', by_pair.reset_index()),
                       ('transitions', pd.DataFrame(transitions)), ('paired', pd.DataFrame(paired(df, targets)))]:
        data.to_csv(args.out / (path + '.csv'), index=False)
    print(totals.loc['total'].to_string())
    n_bad = sum(k['unexplained_state'] for k in transitions)
    print(f'{len(df)} episodes / {len(cases)} matched starts. Unexplained pre-contact state differences: {n_bad}.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path, nargs='?', default=HERE.parent / 'runs')
    p.add_argument('--modes', nargs='+', default=[])
    p.add_argument('--target', nargs='+', help='One or more output strategy names')
    p.add_argument('--cases', type=Path, default=HERE.parent / 'cases.json')
    p.add_argument('--names', nargs='+', help='Require every requested run for each specified starting state')
    p.add_argument('--maps', type=Path, default=HERE.parent)
    p.add_argument('--history', type=Path, nargs='?', const=HERE / 'prev.zip')
    p.add_argument('--older', nargs='+', choices=HIST)
    p.add_argument('--out', type=Path, default=HERE.parent / 'report')
    evaluate(p.parse_args())
