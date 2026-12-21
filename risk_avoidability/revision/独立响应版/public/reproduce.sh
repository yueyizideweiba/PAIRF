#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c frozen.sha256
if [[ "${1:-}" != "--simulate" ]];then
    mkdir -p "${TMPDIR:-/tmp}"
    d="$(mktemp -d)"
    cp analyze.py episodes.jsonl.gz motorway_cases.csv "$d/"
    (cd "$d";python -B analyze.py)
    for f in runs summary contacts paired contrasts changes;do cmp "$d/$f.csv" "$f.csv";done
    rm "$d"/{analyze.py,episodes.jsonl.gz,motorway_cases.csv,runs.csv,summary.csv,contacts.csv,paired.csv,contrasts.csv,changes.csv}
    rmdir "$d";exit 0
fi
: "${U:?export U as an absolute path to a deployed BehaviorBench}"
: "${HOME25:?export HOME25 as an empty scratch directory on a volume with enough room}"
source setup.sh
(cd "$U";sha256sum -c --quiet "$B/upstream/model.sha256")
python "$B/load_maps.py"
python "$B/nuplan.py"
python "$B/compile_nu.py"
python "$B/role_maps.py"
python "$B/test_native.py" authors idm
python "$B/run.py" pair idm
for f in waymo_cases.csv nu_run.csv motorway_cases.csv;do
 LIST=$f python "$B/pool.py" all idm
 LIST=$f python "$B/pool.py" pair idm
done
LIST=role_cases.csv python "$B/pool.py" pair idm ppo
python "$B/native.py" waymo_cases.csv nu_run.csv random.csv role_cases.csv
CUDA_VISIBLE_DEVICES=0 python "$B/smart.py" waymo_cases.csv nu_run.csv random.csv
python "$B/stress.py"
python "$B/probe.py" 0 1
python "$B/analyze.py" --collect --stress
