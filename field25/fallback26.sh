set -eu
X=$(cd "$(dirname "$0")" && pwd)
source "${V:-$X/../field20}/env21.sh"
export PYTHONPATH="$X:$PYTHONPATH"
cd "$R"
tag=$1;num=$2;shift 2
pid=()
for ((i=0;i<num;i++));do
  python "$X/fallback26.py" "$tag" $i "$num" "$@" >"$X/$tag.$i.log" 2>&1 &
  pid+=($!)
done
for p in "${pid[@]}";do wait "$p";done
