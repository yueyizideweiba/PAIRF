#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../carla"
logroot=${LOGROOT:-$(mktemp -d "${TMPDIR:-/tmp}/pairf-watch-XXXXXXXX")}
mkdir -p "$logroot"
logroot=$(realpath "$logroot")
echo "New capture directory $logroot"
for scene in middle merge crossing left; do
  LIVE_ROOT="$logroot/records/$scene" SAVE_ALL=1 PACE=0 bash py ../insight/watch.py --port "${PORT:-26946}" --cases show.json --names "$scene" --modes full --out "$logroot/observed"
done
python -B - "$logroot" <<'PY'
import numpy as np, sys
from pathlib import Path
for scene in ('middle','merge','crossing','left'):
    files=sorted((Path(sys.argv[1])/'records'/scene).glob('state*.npz'))
    assert len(files)==28
    for file in files:
        with np.load(file) as d, np.load(Path('../insight/records')/scene/file.name) as ref:
            assert d.files==ref.files
            for key in d:
                np.testing.assert_allclose(d[key],ref[key],atol=1e-7,rtol=1e-7,err_msg=str(file)+' / '+key)
    print(scene, '28 decisions matched')
PY
