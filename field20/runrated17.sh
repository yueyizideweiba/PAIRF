set -e
cd "$U";source setup.sh; export OMP_THREAD_LIMIT=1 OMP_WAIT_POLICY=PASSIVE
for ((i=0;i<$1;i++));do python -u "$V/runrated17.py" >"$W/rated${2}_$i" 2>&1 &done
wait
