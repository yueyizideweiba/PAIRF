set -eu
source "$(dirname "$0")/env21.sh"
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
source "$V/setup21pub.sh"
mkdir -p /tmp/run21
pids=()
for j in {0..7}; do
 python "$V/mask23pub.py" "$j" 8 > /tmp/run21/mask23.$j 2>&1 &
 pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
