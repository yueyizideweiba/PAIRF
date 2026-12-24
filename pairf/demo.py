"""Read the archived simulation and compare it with the manuscript counts with Python alone."""
from collections import Counter
from pathlib import Path
import csv
import gzip
import json

ROOT = Path(__file__).resolve().parent


def show_decision():
    print('CARLA Town05 | weak47 | t = 1.50 s')
    print('policy          target(m)   brake(m/s²)   E-X     E-Y     first contact')
    states = []
    for mode in ('no_steer', 'only_primary', 'lean'):
        with gzip.open(ROOT / 'examples/weak47' / (mode + '.json.gz')) as f:
            data = json.load(f)
        log = data['log']
        states.append([r['xyz'] for r in log[:31]])
        info = log[30]['info']
        x, y = info['by_pair'][info['k']][:2]
        impact = 'none'
        if data['collisions']:
            frame, a, b, _ = min(data['collisions'])
            impact = f"{a}-{b} at {(frame-log[0]['frame'])/20:.2f} s"
        print(f"{mode:14} {info['target']:8.1f} {info['brake']:12.1f}    {x:.3f}   {y:.3f}   {impact}")
    if not states[0] == states[1] == states[2]:
        raise ValueError('Different observations at or before the decision')


def show_pairs():
    groups = {}
    with (ROOT / 'analysis/isolation.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['scope'] not in ('all', 'fresh'):
                continue
            key = tuple(r[k] for k in ('scope', 'batch', 'family', 'scene'))
            pair = groups.setdefault(key, {})
            if r['method'] in pair:
                raise ValueError(f'Duplicate entry for {key}')
            pair[r['method']] = r
    print('\nArchived runs | ego, other vehicles, any contact, passed, short, hard braking')
    cols = ('ego', 'neighbor', 'contact', 'done', 'short', 'strong_brake')
    for scope, label in [('all', 'A'), ('fresh', 'B')]:
        sample = [v for k, v in groups.items() if k[0] == scope]
        if len(sample) != 96:
            raise ValueError(f'Expected 96 pairs in {label}')
        for method in ('one_responding', 'lean'):
            counts = Counter()
            for pair in sample:
                row = pair[method]
                if sum(int(row[c]) for c in ('contact', 'done', 'short')) != 1:
                    raise ValueError('Invalid episode classification')
                counts.update({c: int(row[c]) for c in cols})
            print(f"{label}  {method:15}", *(counts[k] for k in cols))
    for code in ('ego', 'neighbor'):
        delta = Counter(int(p['lean'][code]) - int(p['one_responding'][code]) for p in groups.values())
        print(f'{code}: removed {delta[-1]}, added {delta[1]}, unchanged {delta[0]}')


if __name__ == '__main__':
    show_decision()
    show_pairs()
    from publication.results import report
    report()
