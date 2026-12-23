"""Recover the current speed of each ego from the LevelX recording at the matching track and frame."""
from pathlib import Path
import argparse, hashlib, io
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np


def read_speed(data, rec, group):
    ds, r = rec
    folder = data / (ds + '-dataset')
    key = 'trackId'
    if ds == 'highD':
        key = 'id'
        folder = folder / 'highD-dataset-v1.0'
    folder = folder / 'data'
    fps = pd.read_csv(folder / f'{r:02d}_recordingMeta.csv').iloc[0].frameRate
    assert fps == 25
    track = (pd.read_csv(folder / f'{r:02d}_tracks.csv',
                         usecols=[key, 'frame', 'xVelocity', 'yVelocity'])
             .set_index([key, 'frame'], verify_integrity=True))
    idx = track.index.get_indexer(pd.MultiIndex.from_frame(group[['e', 'f']]))
    assert (idx >= 0).all(), (ds, r)
    states = track.iloc[idx]
    speed = np.hypot(states.xVelocity.to_numpy(), states.yVelocity.to_numpy())
    assert np.isfinite(speed).all()
    return pd.Series(speed, index=group.index)


def verify_join(inputs, fname, raw):
    table = pd.read_csv(inputs / fname)
    raw = raw.copy()
    raw['recording'] = raw.ds + '_' + raw.r.astype(str)
    assert raw.shape[0] == len(table)
    ids = raw[['ds', 'r', 'e', 'f']].iloc[::20].reset_index(drop=True)
    assert not ids.duplicated().any()
    assert np.array_equal(raw[['ds','r','e','f']].values, ids.values.repeat(20, axis=0))
    assert (raw.action.to_numpy().reshape(-1,20) == np.arange(20)).all()
    for col in table:
        if np.issubdtype(table[col].dtype, np.floating):
            np.testing.assert_allclose(table[col], raw[col], atol=1e-12, rtol=1e-12)
        else:
            np.testing.assert_array_equal(table[col], raw[col])
    ids['part'] = fname.split('.')[0]
    ids['row'] = np.arange(len(ids))
    ids['recording'] = table.recording.values[::20]
    return ids


def extract(root, out, jobs):
    archive = root / 'revision/多场景验证版/PAIRF_实验与复现.zip'
    inputs = root / 'revision/决策解析版/audit/method/inputs'
    hashes = {name: h for h, name in (line.split() for line in
                                        (inputs / 'source.sha256').read_text().splitlines())}
    with ZipFile(archive) as z:
        def read(name):
            payload = z.read(name)
            assert hashlib.sha256(payload).hexdigest() == hashes[name]
            return pd.read_csv(io.BytesIO(payload), compression='gzip')
        primary = read('field20/study/actions3.csv.gz')
        supplemental = pd.concat([read(f) for f in sorted(hashes) if f.endswith('.rep.gz')],
                                 ignore_index=True)
    keys = pd.concat([verify_join(inputs, 'main.csv.gz', primary),
                      verify_join(inputs, 'extra.csv.gz', supplemental)], ignore_index=True)
    assert not keys.duplicated(['ds','r','e','f']).any()
    data = root / 'highD_inD_exiD_rounD'
    with ThreadPoolExecutor(jobs) as pool:
        tasks = [pool.submit(read_speed, data, rec, group)
                 for rec, group in keys.groupby(['ds','r'])]
        values = pd.concat([t.result() for t in tasks])
        assert set(values.index) == set(keys.index)
    keys['speed'] = values
    print(keys.groupby('part')['speed'].describe().round(3))
    print(len(keys), 'origins,', len(tasks), 'recordings. All proposal columns matched.')
    # Only row position, group and speed are needed to rerun the table.
    keys[['part','row','recording','speed']].to_csv(out / 'initial_speed.csv.gz',
           index=False, compression=dict(method='gzip', mtime=0))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root', type=Path, help='Path to risk_avoidability')
    p.add_argument('--out', type=Path, default=Path.cwd())
    p.add_argument('--jobs', type=int, default=3)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    extract(a.root, a.out, a.jobs)
