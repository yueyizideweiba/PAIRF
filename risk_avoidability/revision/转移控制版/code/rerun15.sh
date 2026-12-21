set -eu
: "${R:?set R}" "${V:?set V}"
cd "$R"
g++ -O3 -std=c++17 -march=native -shared -fPIC "$V/response5.cpp" -o "$V/long5.so"
for i in 10 14;do
 g++ -O3 -std=c++17 -march=native -shared -fPIC "$V/response$i.cpp" -o "$V/ego$i.so"
done
g++ -O3 -std=c++17 -march=native -shared -fPIC "$V/roll15.cpp" -o "$V/roll15.so"
for script in run15 run15c run15d run15e run15f;do
 n=9
 if [[ "$script" == run15d || "$script" == run15f ]];then n=8;fi
 if [[ "$script" == run15e ]];then n=5;fi
 for ((i=1;i<=n;i++));do bash "$V/$script.sh" "$i";done
done
bash "$V/sensitivity15.sh"
bash "$V/cross15.sh"
bash "$V/validate15.sh"
for s in "primary resume 978013 1024" "final restart 514208 768";do
 python "$V/conditional15.py" $s majority clear
 python "$V/regret15.py" $s
done
python "$V/report15.py"
python "$V/ablate15.py"
python "$V/diverge15.py"
python "$V/episode15.py"
