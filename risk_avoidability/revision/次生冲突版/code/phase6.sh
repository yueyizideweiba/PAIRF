set -eu
python "$V/lock4.py" "$V/phase6.lock" "$V"/{solver6.py,response5.cpp,traffic6.py,phase6.sh,study/map37.pt}
batch(){ python "$V/traffic6.py" "$@" ; }
batch fresh hesitate 998501 1024 guard guardraw &
batch fresh yieldlate 998502 1024 guard guardraw &
batch primary resume 978013 1024 guard guardraw &
batch primary cross 966272 1024 guard guardraw &
batch primary merge 966271 1024 guard guardraw &
batch primary abort 966273 1024 guard guardraw &
batch primary cutbrake 966274 1024 guard guardraw &
wait
batch blind timid 1021731 1024 guard node sum guardraw pair brake &
batch blind signal 1021732 1024 guard node sum guardraw pair brake &
wait
