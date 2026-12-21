set -eu
python "$V/lock4.py" "$V/holdout8.lock" "$V"/{stress8.py,traffic8.py,gap8.py,holdout8.sh,solver6.py,response5.cpp,study/map37.pt}
for method in node guard guardraw paired8 pair;do
  for scene in alert accept;do
     python "$V/gap8.py" gap "$scene" 1704551 2048 "$method" &
  done
  if [[ "$method" == guardraw ]];then wait;fi
done
wait
