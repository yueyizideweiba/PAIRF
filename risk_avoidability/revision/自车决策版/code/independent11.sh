set -e
cd "$R"
run_test9(){
  local engine=$1 label=$2 kind=$3 seed=$4 n=$5
  shift 5
  python -u "$V/$engine.py" "$label" "$kind" "$seed" "$n" "$@" 
}
for spec in primary:cross:966272 primary:merge:966271 primary:resume:978013 primary:cutbrake:966274 primary:abort:966273 ;do
 IFS=: read -r label kind seed <<< "$spec"
 run_test9 traffic11 "$label" "$kind" "$seed" 1024 independent &
done
wait
