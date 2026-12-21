set -eu
cd "$(dirname "$0")"
export PROGRAM=dominance27.py OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c frozen_a.sha256 corridor.sha256 dominance.sha256
for args in 'strict 41361999' 'stress 86542037'; do
 set -- $args
 bash run.sh "$1" 8 576 "$2" hold ref direct worst pair raw tail diff soft
 python stats27.py "$1"
done
