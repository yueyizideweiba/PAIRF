#!/usr/bin/env bash
# Isolated replay only writes to a temporary folder and the optional source cache.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c checksums.sha256 --quiet
temporary="$(mktemp -d)"
trap 'rm -rf -- "$temporary"' EXIT
mkdir -p "$temporary/rear" "$temporary/solver"
cp ../{brake,replay,source,reactive,truncation,recovery,continuation,reserve,deficit}.py "$temporary/"
cp ../solver/{paired_braking,pairf}.py "$temporary/solver/"
cp compare.py extend.py extract.py radar.csv "$temporary/rear/"
if [[ ${1:-} == --source ]]; then
    python -B "$temporary/rear/extract.py"
    cmp screen.csv "$temporary/rear/screen.csv"
    cmp radar.csv "$temporary/rear/radar.csv"
fi
python -B "$temporary/rear/compare.py"
python -B "$temporary/rear/extend.py"
for name in fixed bias responsive totals traces decelerating; do
    cmp "$name.csv" "$temporary/rear/$name.csv"
done
echo "All six outcome files match the archive byte for byte."
