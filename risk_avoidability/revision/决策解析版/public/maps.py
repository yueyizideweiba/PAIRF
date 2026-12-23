"""Build only the benchmark instances and the empty policy's shape-inference links."""
from pathlib import Path
import pandas as pd, json, gzip, hashlib, sys
from pufferlib.ocean.drive.drive import save_map_binary
root = Path(__file__).parent
meta = pd.read_csv(root/'waymo_sources.csv').set_index('j')
out = Path('maps/validation')
out.mkdir(exist_ok=True, parents=True)
for j in pd.read_csv(root / sys.argv[1]).j:
    path = out / f'map_{j:06d}.bin'
    raw = gzip.decompress(Path(f'raw/{j}.json.gz').read_bytes())
    h = meta.loc[j]
    assert hashlib.sha256(raw).hexdigest() == h.sha256
    a = json.loads(raw)
    assert a['scenario_id'] == h.scenario
    if not path.exists():
        save_map_binary(a, str(path), j)
    if j != 11342:
        example = path
    print(j, flush=True)
# PPO constructs an unused environment for its tensor dimensions.
# These aliases cannot coincide with an evaluated scenario (j >= 9386).
for i in range(100):
    path = out / f'map_{i:06d}.bin'
    if not path.exists():
        path.symlink_to(example.name)
