"""Check all CARLA state archives and independently re-tabulate the reported outcomes."""
import csv
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
COUNTS = dict(tests=160, demonstrations=20, camera=12, explor=8,
              before=32, after=96, ordinary=32, cautious=32)
TABLES = ('demo', 'demo_table', 'trial', 'trial_table', 'paired_commands',
          'same_initial', 'video_verification', 'test_merge', 'test_merge_table',
          'ordinary_merge', 'ordinary_merge_table', 'overlaps')


def archive(path):
    with gzip.open(path, 'rt', encoding='utf-8') as fp:
        return json.load(fp)


def check():
    for manifest in ('frozen', 'reserve', 'ordinary'):
        subprocess.run(['sha256sum', '--quiet', '-c', manifest + '.sha256'],
                       cwd=ROOT, check=True)
    for name in ('README.md', 'reproduce.md', 'index.html'):
        doc = (ROOT / name).read_text(encoding='utf-8')
        for item in re.findall(r'(?:href="|src="|poster="|\]\()([^")]+)', doc):
            u = urlparse(item)
            if u.scheme or not u.path:
                continue
            assert (ROOT / unquote(u.path)).exists(), (name, item)
    for folder, expected in COUNTS.items():
        files = sorted((ROOT / folder).glob('*/*.json.gz'))
        assert len(files) == expected, folder
        for path in files:
            z = archive(path)
            assert z['mode'] == path.name.split('.')[0]
            assert len(z['log']) == 136 and len(z['boxes']) == 6, path
            frame = z['log'][0]['frame']
            for i, s in enumerate(z['log']):
                assert s['step'] == i and s['frame'] == frame+i and len(s['xyz']) == 6, path
    print('Verified', sum(COUNTS.values()), 'records × 136 observations.')
    a, b = (json.loads((ROOT / (name+'.json')).read_text()) for name in ('confirm', 'ordinary'))
    assert len(a) == 32 and set(a) == set(b)
    for n in a:
        assert a[n]['stimulus']['length'] == 35
        a[n]['stimulus']['length'] = 0
        assert a[n] == b[n]
        for event, normal in (('before','ordinary'), ('after','cautious')):
            u, v = (archive(ROOT / f / n / 'full.json.gz') for f in (event, normal))
            step = u['spec']['stimulus']['start']
            for x, y in zip(u['log'][:step+1], v['log'][:step+1]):
                assert x['xyz'] == y['xyz'] and x['v'] == y['v'], (n,event,x['step'])
    print('32 paired merge controls match through the emergency trigger.')
    with tempfile.TemporaryDirectory(dir=ROOT, prefix='verify_') as tmp:
        directory = Path(tmp)
        for item in [*COUNTS,'Town05_lanes.npz']:
            (directory / item).symlink_to(ROOT / item)
        for script in ['analysis.py','analyze_merging.py','boxes.py']:
            subprocess.run([sys.executable, '-B', str(ROOT / script)], cwd=directory,
                           stdout=subprocess.DEVNULL, check=True,
                           env=dict(os.environ, OPENBLAS_NUM_THREADS='1'))
        for name in TABLES:
            file = name + '.csv'
            assert (directory / file).read_bytes() == (ROOT / file).read_bytes(), file
    with (ROOT / 'video_verification.csv').open() as fp:
        for row in csv.DictReader(fp):
            assert row['same'] == 'True' and all(float(row[k]) == 0 for k in ('xyz','cmd','v','steer'))
    print('All 12 regenerated CSV files match. Camera states and commands agree.')


if __name__ == '__main__':
    check()
