set -eu
python "$V/lock4.py" "$V/challenge5.lock" "$V"/{solver6.py,response5.cpp,traffic6.py,challenge5.py,challenge5.sh,study/map37.pt}
for spec in resume:1307241 signal:1307242 hesitate:1307243 timid:1307244 yieldlate:1307245 ;do
 python "$V/challenge5.py" mutual "${spec%:*}" "${spec#*:}" 1024 guard node pair sum guardraw &
done
wait
