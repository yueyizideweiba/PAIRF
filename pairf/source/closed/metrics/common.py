"""Log readers for six-vehicle synchronous CARLA runs. No CARLA client required."""
import gzip
import hashlib
import json
import re
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = "EXYABC"
HZ = 20
N_BOOT = 20000
SEED = 4102
HIST = {
    "prev_basiceq": ("agents", "basiceq"),
    "prev_behavioreq": ("agents", "behavioreq"),
    "prev_full": ("agents", "full"),
    "prev_reserve": ("reserve", "full"),
    "prev_reserveDirect": ("reserve", "direct"),
    "prev_reserveNoP": ("reserve", "noP"),
}


def family(name):
    return re.sub(r'\d+$', '', name).rstrip('_-')


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def read_file(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def load_sources(runs, modes, history=None, older=None):
    """Map output method names to (directory or archive, subfolder, log stem)."""
    paths = {m: (runs, '', m) for m in modes}
    if history:
        for name in (older or HIST):
            check(name not in paths, 'Duplicate method ' + name)
            paths[name] = (history, *HIST[name])
    check(paths and len(set(modes)) == len(modes), 'Supply at least one distinct strategy')
    return paths


class Runs:
    def __init__(self, sources):
        self.paths = sources
        self.archives = {}
        self.stack = ExitStack()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stack.close()

    def read(self, scene, method, spec):
        base, sub, m = self.paths[method]
        rel = Path(sub) / scene / (m + '.json.gz')
        if base.is_file():
            if base not in self.archives:
                self.archives[base] = self.stack.enter_context(ZipFile(base))
            seq = self.archives[base].read(rel.as_posix())
        else:
            seq = (base / rel).read_bytes()
        z = json.loads(gzip.decompress(seq))
        check(z['mode'] == m and z['spec'] == spec, 'Wrong spec or mode ' + str(rel))
        check(len(z['log']) == spec['steps'] + 1, 'Incomplete log ' + str(rel))
        check(tuple(z['actors'].values()) == tuple(LABELS), 'Unexpected vehicle order ' + str(rel))
        fr = z['log'][0]['frame']
        for i, a in enumerate(z['log']):
            check(a['step'] == i and a['frame'] == i + fr, 'Frame gap ' + str(rel))
        check(all(fr < v[0] <= fr + spec['steps'] for v in z['collisions']),
              'Unexpected collision outside interval ' + str(rel))
        return z, hashlib.sha256(seq).hexdigest()


def case_list(cases_file, names):
    cases = json.loads(cases_file.read_text(encoding='utf-8'))
    names = names or list(cases)
    check(len(names) == len(set(names)) and set(names) <= set(cases), 'Invalid scene names')
    return {k: cases[k] for k in sorted(names)}


def first_events(z):
    """First physical frame of each unordered pair. One contact can trigger two sensors."""
    start = z['log'][0]['frame']
    pairs = {}
    for f, a, b, *_ in z['collisions']:
        key = ''.join(sorted((a, b)))
        pairs[key] = min(pairs.get(key, f - start), f - start)
    return pairs


def bootstrap(keys, seed=SEED, n=N_BOOT):
    """Sample scenarios, not logs, windows, neighbor rows or collision pairs."""
    rng = np.random.default_rng(seed)
    groups = np.array([family(s) for s in keys])
    indices = []
    for name in sorted(set(groups)):
        ii = np.flatnonzero(groups == name)
        indices.append(ii[rng.integers(len(ii), size=(n, len(ii)))])
    return np.column_stack(indices)
