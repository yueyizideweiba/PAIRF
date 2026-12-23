"""Re-evaluate three policies at the same recorded decision, with no live server."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent


def observation(row):
    xyz = np.array(row['xyz'])
    xy = xyz[:, [0, 1, 3]]
    xy[:, 2] = np.deg2rad(xy[:, 2])
    return np.array(row['pos']), np.array(row['v']), xy, xyz[:, 4:6]


def main():
    os.chdir(ROOT / 'closed')
    sys.path.insert(0, str(Path.cwd()))
    import following as f
    from compact import Planner
    if not Path('Town05_lanes.npz').exists():
        sys.exit('Generate the local map first with bash pairf/prepare_map.sh')
    f.maps = dict(np.load('Town05.npz'))
    f.net, f.area, f.lines, f.tree = f.startup()
    print('policy          target(m)   brake(m/s²)   E-X     E-Y')
    for mode in ('no_steer', 'only_primary', 'lean'):
        with gzip.open(ROOT / 'examples' / 'weak47' / (mode + '.json.gz')) as fh:
            episode = json.load(fh)
        spec = episode['spec']
        planner = Planner([r[0] for r in spec['poses']], spec['targets'], spec['cruise'][0], mode)
        # The archive starts at t=0. Seed committed state from t=0.75;
        # the next full 17-observation windows end at 1.00, 1.25 and 1.50 s.
        frames = episode['log']
        assert all(not r['info']['target'] for r in frames[:16:5])
        planner.primary = frames[15]['info']['primary']
        for step in (20, 25, 30):
            output = planner.decide([observation(r) for r in frames[step-16:step+1]])
            expected = frames[step]['info']
            for key in ('target', 'brake', 'score', 'by_pair', 'allowed'):
                np.testing.assert_allclose(output[key], expected[key], atol=1e-5)
        x, y = output['by_pair'][output['k']][:2]
        print(f"{mode:14} {output['target']:8.1f} {output['brake']:12.1f}    {x:.3f}   {y:.3f}")


if __name__ == '__main__':
    main()
