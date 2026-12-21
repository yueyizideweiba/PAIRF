set -e
cd "$R"
run_test9(){
  local engine=$1 label=$2 kind=$3 seed=$4 n=$5
  shift 5
  python -u "$V/$engine.py" "$label" "$kind" "$seed" "$n" "$@" 
}
for spec in primary:cross:966272 primary:merge:966271 primary:resume:978013 primary:cutbrake:966274 primary:abort:966273 fresh:hesitate:998501 fresh:yieldlate:998502 blind:timid:1021731 blind:signal:1021732;do
 IFS=: read -r label kind seed <<< "$spec"
 run_test9 traffic12 "$label" "$kind" "$seed" 1024 strict strictbase concord &
done
wait
for spec in resume:1307241 signal:1307242 hesitate:1307243 timid:1307244 yieldlate:1307245;do
 run_test9 mutual12 mutual "${spec%:*}" "${spec#*:}" 1024 strict strictbase concord &
done
for kind in occluded aware;do
 run_test9 unseen12 novel "$kind" 1840577 2048 strict strictbase concord &
done
wait
for kind in aware occluded;do
 run_test9 reserve12 reserve "$kind" 2110705 1536 strict strictbase concord &
 run_test9 dense12 dense "$kind" 2718346 1536 strict strictbase concord &
done
wait
