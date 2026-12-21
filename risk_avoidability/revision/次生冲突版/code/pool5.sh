export OMP_THREAD_LIMIT=1 OMP_WAIT_POLICY=PASSIVE
source setup.sh
export PYTHONPATH=$PWD:$PYTHONPATH
mkdir -p log
for i in $(seq 0 $(($3-1)));do python "$V/public5.py" $(($i+$1)) "$2" "$3" "${@:4}" > "$4_$5_$i.txt" 2>&1 & done
wait
