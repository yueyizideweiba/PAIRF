set -e
cd "$R"
g++ -O3 -std=c++17 -march=native -shared -fPIC "$V/stress14.cpp" -o "$V/stress14.so"
pids=()
for part in restart:411652 resume:411653 cross:411654;do
 kind=${part%%:*}; seed=${part#*:}
 python -u "$V/stressTest14.py" locked "$kind" "$seed" 768 stress14 >"$W/stress$kind" 2>&1 & pids+=($!)
done
for p in "${pids[@]}";do wait "$p";done
