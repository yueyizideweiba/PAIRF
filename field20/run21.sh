set -eu
source "$(dirname "$0")/env21.sh"
cd "$R"
mkdir -p /tmp/run21
job=$1; n=$2; shift 2
pids=()
for ((i=0;i<n;i++)); do
 python "$V/$job.py" $i $n "$@" > "/tmp/run21/$job.$i" 2>&1 &
 pids+=($!)
done
for i in "${pids[@]}"; do wait "$i"; done
grep RESULT /tmp/run21/$job.[0-9]
