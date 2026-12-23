#!/usr/bin/env bash
# Verify entirely from archived observations, or rerun the final simulation in a separate workspace.
set -eo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
cd "$base"
sha256sum --quiet -c planner.sha256
for phase in former pilot; do
    (cd "$phase" && sha256sum --quiet -c --ignore-missing planner.sha256)
done
if test -f archive.sha256; then sha256sum --quiet -c archive.sha256; fi
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
cp summaries.py episodes.json.gz test.csv secondary.csv reserve.py role_cases.csv motorway_cases.csv waymo_pool.csv map_evidence.jsonl.gz "$tmp/"
python -B "$tmp/reserve.py"
cmp test.csv "$tmp/test.csv"
cmp reserve.csv "$tmp/reserve.csv"
python -B "$tmp/summaries.py" > "$tmp/statistics.log"
for col in episodes contrasts contacts summary tests; do cmp "$col.csv" "$tmp/$col.csv"; done
python -B verify.py
printf 'Summary tables match the archive byte for byte.\n'
if [[ "${1:-}" != "--simulate" ]]; then exit 0; fi
: "${U:?set U to an absolute path containing the upstream build}"
: "${HOME25:?set HOME25 to an empty absolute run directory}"
[[ "$U" == /* && "$HOME25" == /* && "$HOME25" != "$U" ]]
if [[ -d "$HOME25" && -n "$(ls -A "$HOME25")" ]]; then
    echo "Use an empty HOME25 so old results cannot enter the new run." >&2
    exit 1
fi
mkdir -p "$HOME25/code"
cp -a "$base/." "$HOME25/code/"
export V="$HOME25/code/adapter"
export R="$(cd "$base/../../.." && pwd)"
source "$HOME25/code/setup.sh"
(cd "$U" && sha256sum --quiet -c "$B/upstream/model.sha256")
bash "$B/build_local.sh"
if [[ "${2:-}" == "--rescreen" ]]; then
    python "$B/fetch_sources.py" --all
    python "$B/stress32.py"
    cmp "$base/secondary_pool.csv" "$B/secondary_pool.csv"
    cmp "$base/secondary.csv" "$B/secondary.csv"
else
    python "$B/fetch_sources.py"
fi
python "$B/maps.py" test.csv
python "$B/secondary_maps.py"
LIST=test.csv python "$B/pool.py" all idm
LIST=test.csv python "$B/pool.py" extra idm
CUDA_VISIBLE_DEVICES="${SMART_DEVICE:-0}" python "$B/smart.py" test.csv
for list in test.csv secondary.csv; do
    LIST="$list" python "$B/native_locked.py" idm ppo
    LIST="$list" python "$B/execute32.py" idm ppo
done
python "$B/summaries.py" --store --include-pilots
python "$B/followup.py"
python "$B/intervention.py"
python "$B/continued.py"
python "$B/mechanism/recheck.py"
python "$B/verify.py"
for file in episodes.csv contrasts.csv contacts.csv summary.csv tests.csv continued.csv interventions.csv continued_all.json.gz mechanism/robustness.csv mechanism/prediction.csv; do
    cmp "$base/$file" "$B/$file" || { printf 'Differences in %s. See %s.\n' "$file" "$B"; exit 1; }
done
printf 'Final simulation results reproduced from source maps in %s\n' "$HOME25"
