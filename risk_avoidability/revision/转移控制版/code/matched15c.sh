set -e
cd "$U";mkdir -p checked15;source setup.sh;export OMP_THREAD_LIMIT=1 OMP_WAIT_POLICY=PASSIVE
for ((i=0;i<$1;i++));do python -u "$V/matched15c.py" "$i" "$1" >"$W/cc$i" 2>&1 & done
wait
