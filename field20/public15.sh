set -eo pipefail
: "${U:?set scratch}" "${V:?set V}"
cd "$U";source setup.sh
export W="$U" PYTHONPATH="$U:$PYTHONPATH" OMP_THREAD_LIMIT=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p maps/validation log15 checked15
python "$V/fetch15.py" >get15.log
tail -n+2 get15.log|sort -n | cmp - <(tail -n+2 "$V/input15.txt"|sort -n)
python "$V/source15.py"
python "$V/screen9.py" 2592 5152
cmp "$V/study/nine/screen_2592.csv" "$V/study/x15/screen_2592.csv"
python "$V/maps15.py" >maps15.log
for ((k=0;k<600;k++));do
 m=$(printf 'maps/validation/map_%06d.bin' "$k")
 [[ -e "$m" ]] || ln -s map_002592.bin "$m"
done
for bg in idm ppo;do
 bash "$V/pool15.sh" 3 2592 "$bg" hybrid ppo conditioned_normal conditioned_caut pdm conditioned_aggr &
 bash "$V/pool15.sh" 1 2592 "$bg" smart &
done
wait
bash "$V/matched15f.sh" "${JOBS:-8}"
python "$V/evaluate15f.py" public pack
python "$V/strata15.py" build evaluate
