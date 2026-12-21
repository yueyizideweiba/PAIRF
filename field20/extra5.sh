set -eu
sed "/F=alpha/!b;n;a\    if 'plain' in pol: D*=0;P*=0" solver6.py > solver7.py
sed s/solver6/solver7/g traffic6.py > traffic7.py
python lock4.py extra5.lock solver7.py traffic7.py study/network5/wide.pt
cd "$R"
group(){
  python "$V/traffic7.py" "$1" "$2" "$3" 1024 guardplain wideguard guardinc
}
group primary cross 966272 &
group primary resume 978013 &
group primary merge 966271 &
group primary abort 966273 &
group primary cutbrake 966274 &
wait
group fresh hesitate 998501 &
group fresh yieldlate 998502 &
group blind timid 1021731 &
group blind signal 1021732 &
wait
