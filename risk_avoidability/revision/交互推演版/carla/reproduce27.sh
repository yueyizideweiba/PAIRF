#!/usr/bin/env bash
# Use bash server27.sh in a separate terminal with an empty Town10HD_Opt.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(realpath -m "${1:?Output directory required}")
if [[ -e "$out" ]]; then
  echo "Use a new directory for simulator results." >&2
  exit 1
fi
mkdir -p "$out"
tmp=$(mktemp -d "${TMPDIR:-/dev/shm}"/city-replay.XXXXXXXX)
echo "Temporary RGB and log files $tmp"
root=${CARLA_ROOT:-/opt/carla}
client=${CARLA_PYTHON:-$root/py37/bin/python}
run_carla() {
    "$client" system27.py --port "${PORT:-26850}" "$@"
}
for k in left fork weave; do
    if [[ "$k" = left ]]; then
        run_carla --out "$tmp/film" --cases "$k.json" --film --modes noP full
        run_carla --out "$tmp/film" --cases "$k.json" --modes ego direct
    else
        run_carla --out "$tmp/film" --cases "$k.json" --film --modes coast full
        run_carla --out "$tmp/film" --cases "$k.json" --modes ego direct noP
    fi
done
python raw27.py "$tmp/film" "$out"
run_carla --out "$tmp/trials" --cases grid.json --modes ego noP full direct
tar -C "$tmp" -cf "$out/trials.tar" trials
run_carla --out "$tmp/stress" --cases stress.json --modes active pair raw worst drop ego
tar -C "$tmp" -cf "$out/stress.tar" stress
run_carla --out "$tmp/timing" --cases timing.json --modes now_active now_pair now_raw now_links now_drop now_ego
tar -C "$tmp" -cf "$out/timing.tar" timing
run_carla --out "$tmp/factor" --cases timing.json --modes imm_pair ext_pair
tar -C "$tmp" -cf "$out/factor.tar" factor
python verify27.py --root "$out" --replay | tee "$out/validation.txt"
"$client" drive27.py --root "$out" --xodr "$root/CarlaUE4/Content/Carla/Maps/OpenDrive/Town10HD_Opt.xodr" | tee "$out/road_check.txt"
python show27.py --root "$out" fig10 left fork weave
echo "Outputs saved under $out"
