set -e
cd "$U";source setup.sh;export OMP_THREAD_LIMIT=1 OMP_WAIT_POLICY=PASSIVE
python -u "$V/open17.py" >"$W/maps" 2>&1 &
for i in {1..4};do python -u "$V/pool17.py" normal hybrid pdm ppo conditioned_normal conditioned_aggr conditioned_caut >"$W/normal$i" 2>&1 & done
for i in 1 2;do python -u "$V/pool17.py" beam beam >"$W/beam$i" 2>&1 & done
wait
