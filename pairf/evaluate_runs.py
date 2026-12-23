"""Score paired Town05 logs from simulate.sh using the study's original sensor rules."""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'source/closed/lean'))
import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', choices=['all', 'fresh', 'grid'])
    parser.add_argument('runs', type=Path, help='directory printed by simulate.sh')
    parser.add_argument('--reference', type=Path, help='other run directory for only_primary')
    parser.add_argument('--scene', help='score one scene instead of requiring the full batch')
    args = parser.parse_args()
    runs = args.runs.resolve()
    ref = (args.reference or runs).resolve()
    os.chdir(ROOT / 'closed')
    specs = json.loads((ROOT / (args.batch + '.json')).read_text())
    rows, diff, cache = [], [], {}
    for name, spec in specs.items():
        if name.startswith('third_') or (args.scene and name != args.scene):
            continue
        batch, scene = name.split('_') if '_' in name else ('grid', name)
        family = 'middle' if batch == 'grid' else analyze.family(scene)
        key = dict(scope=args.batch, batch=batch, scene=scene, family=family)
        results = []
        for folder, method in [(ref, 'only_primary'), (runs, 'lean')]:
            log = folder / name / (method + '.json.gz')
            result = analyze.episode(log, spec, method, key, cache)
            results.append(result)
            rows.append(result[0])
        diff.append(analyze.difference(key, *results))
    if not rows:
        parser.error('No matching evaluation scenes')
    table = pd.DataFrame(rows)
    totals = analyze.totals(table, ['scope', 'method'])
    print(totals[['scope', 'method', 'n', 'ego', 'neighbor', 'contact', 'done', 'short', 'strong_brake']].to_string(index=False))
    output = runs / ('metrics_' + (args.scene or args.batch))
    output.mkdir(exist_ok=True)
    for name, data in [('trials', table), ('pairs', pd.DataFrame(diff)), ('totals', totals)]:
        data.to_csv(output / (name + '.csv'), index=False)


if __name__ == '__main__':
    main()
