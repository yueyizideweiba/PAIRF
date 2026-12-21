set -e
source "$(dirname "$0")/setup25.sh"
task=$1; n=$2; shift 2
pids=()
for ((i=0;i<n;i++));do 
python "$B/run25.py" "$task" "$@" > "$B/${task}_$i.log" 2>&1 &
pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";done
