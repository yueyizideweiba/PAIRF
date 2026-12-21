set -eu
cd "$R"
python -u "$V/retain16.py" primary resume 978013 1024
python -u "$V/retain16.py" final restart 514208 768
for i in 1 2 3 4; do
  (
  python -u "$V/retain16.py" test15 restart "$((4435700+i))" 768
  if [[ $i -le 2 ]];then
     python -u "$V/retain16.py" balance resume "$((7631430+i))" 768
  else
     python -u "$V/retain16.py" balance restart "$((7631418+i))" 768
  fi
  ) &
done
wait
