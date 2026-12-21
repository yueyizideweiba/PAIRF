set -eo pipefail
cd "$W"
source setup.sh
export OMP_THREAD_LIMIT=1 OMP_WAIT_POLICY=PASSIVE PYTHONPATH="$PWD:$PYTHONPATH"
pids=()
for ((i=0;i<$1;i++));do
python "$V/base15.py" "$i" "$1" "${@:2}" >"auditout_$2_$3_$4_$i" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p";done
