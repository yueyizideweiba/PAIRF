"""Fetch frozen Waymo validation data used by BehaviorBench. Run from the simulation directory."""
import concurrent.futures
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import requests

B = Path(__file__).parent
VERSION = '96fdbc298733daca450c42f7fad441d21467a717'
URL = f'https://huggingface.co/datasets/EMERGE-lab/GPUDrive/resolve/{VERSION}/'
def read(name):
    with (B / name).open(newline='') as src:
        yield from csv.DictReader(src)

def install(rec):
    path = Path("raw") / (rec['j'] + '.json.gz')
    for attempt in range(4):
        if path.exists():
            data = gzip.decompress(path.read_bytes())
        else:
            try:
                req = requests.get(URL + rec['file'], timeout=45)
                req.raise_for_status()
                data = req.content
            except requests.exceptions.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
                continue
        if hashlib.sha256(data).hexdigest() != rec['sha256']:
            raise ValueError('unexpected map checksum ' + rec['file'])
        raw = json.loads(data)
        assert raw['scenario_id'] == rec['scenario']
        count = sum(bool(o['valid'][0]) for o in raw['objects'])
        if not path.exists():
            part = path.with_suffix('.part')
            part.write_bytes(gzip.compress(data, compresslevel=1, mtime=0))
            part.replace(path)
        return int(rec['j']), count

if __name__ == '__main__':
    first = {r['j'] for r in read('test.csv')}
    second = {r['parent'] for r in read('secondary.csv')}
    assert len(first | second) == 62
    records = [r for r in read('waymo_sources.csv') if r['j'] in (first | second) or '--all' in sys.argv]
    Path("raw").mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        m = dict(pool.map(install, records))
    assert len(m) == (2560 if '--all' in sys.argv else 62)
    assert {i:c for i,c in m.items() if str(i) in first and c>128} == {11342:134}
    print('Waymo validation files checked', len(m))
