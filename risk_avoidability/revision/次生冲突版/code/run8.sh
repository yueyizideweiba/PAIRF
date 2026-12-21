set -eu
python "$V/lock4.py" "$V/run8.lock" "$V"/{stress8.py,traffic8.py,mutual8.py,run8.sh}
for spec in primary:cross:966272 primary:resume:978013 fresh:hesitate:998501 fresh:yieldlate:998502 blind:timid:1021731 blind:signal:1021732;do
 IFS=: read -r label kind seed <<<"$spec"
 python "$V/traffic8.py" "$label" "$kind" "$seed" 1024 paired8 netdiff &
done
wait
for spec in resume:1307241 signal:1307242 hesitate:1307243 timid:1307244 yieldlate:1307245;do
 python "$V/mutual8.py" mutual "${spec%:*}" "${spec#*:}" 1024 paired8 netdiff &
done
wait
