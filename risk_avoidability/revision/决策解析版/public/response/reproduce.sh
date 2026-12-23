#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
(cd "$here" && sha256sum --quiet -c frozen.sha256 analysis.sha256 checks.sha256)
(cd "$root" && sha256sum --quiet -c archive.sha256)
export RESULTS_OUT="$tmp"
python -B "$here/analyze.py"
python -B "$here/diagnose.py"
for f in summary contact contrasts episodes tests by_role actuator margins; do cmp "$here/$f.csv" "$tmp/$f.csv";done
echo 'Offline verification passed.'
if [[ "${1:-}" != --simulate ]];then exit 0;fi
: "${U:?location of installed BehaviorBench}"
: "${HOME25:?short empty path for a fresh simulation}"
[[ "$U" == /* && "$HOME25" == /* && "${#HOME25}" -le 24 ]]
[[ ! -d "$HOME25" || -z "$(ls -A "$HOME25")" ]]
mkdir -p "$HOME25/code"
cp -a "$root/." "$HOME25/code/"
export R="$(cd "$root/../../.." && pwd)"
export V="$HOME25/code/adapter"
source "$HOME25/code/setup.sh"
M="$B/response"
bash "$B/build_local.sh"
if [[ "${2:-}" == --rescreen ]]; then
 python "$B/fetch_sources.py" --all
 python "$M/screen.py"
 cmp "$M/selected.csv" "$here/selected.csv"
else
 python - <<'PY'
import csv,pathlib,fetch_sources
ids={r['parent'] for r in csv.DictReader((pathlib.Path(fetch_sources.B)/'response'/'selected.csv').open())}
for rec in fetch_sources.read('waymo_sources.csv'):
 if rec['j'] in ids:fetch_sources.install(rec)
PY
fi
python "$M/build_maps.py"
LIST=response/selected.csv python "$B/native_locked.py" idm ppo
python "$M/execute.py" idm ppo
python "$M/continue_cases.py"
export RESULTS_OUT="$M"
python "$M/analyze.py" --compile
python "$M/limited.py"
python "$M/check_pulses.py"
mkdir precision
sed 's/round(float(v\[i\]),7)/float(v[i])/g' "$M/pair38.py" > precision/pair38.py
cp "$M/execute.py" "$M/precision.py" precision/
python precision/precision.py
cp precision.json "$M/"
python "$M/diagnose.py"
for f in summary contact contrasts episodes tests by_role actuator margins pulses; do cmp "$here/$f.csv" "$M/$f.csv";done
echo 'Matched aggregate and event tables.'
