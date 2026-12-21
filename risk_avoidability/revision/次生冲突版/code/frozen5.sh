#!/bin/bash
set -eu
python "$V/lock4.py" "$V/frozen5.lock" "$V"/{solver5.py,response5.cpp,traffic5.py,assist4.py,loop.py,forecast5.py,frozen5.sh,study/map37.pt,study/network5/wide.pt}
g++ -std=c++17 -O3 -march=native -shared -fPIC "$V/response5.cpp" -o "$V/long5.so"
run_batch(){
  python "$V/traffic5.py" primary "$1" "$2" 1024 sum node sumnoinc widesum sumunpaired pair
}
run_batch cross 966272 & a=$!
run_batch merge 966271 & b=$!
run_batch abort 966273 & c=$!
run_batch cutbrake 966274 & d=$!
wait "$a";wait "$b";wait "$c";wait "$d"
run_batch resume 978013 & a=$!
python "$V/traffic5.py" fresh hesitate 998501 1024 sum node sumnoinc widesum sumunpaired pair brake & b=$!
python "$V/traffic5.py" fresh yieldlate 998502 1024 sum node sumnoinc widesum sumunpaired pair brake & c=$!
wait "$a";wait "$b";wait "$c"
