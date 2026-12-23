set -eu
cd "$(dirname "$0")"
sha256sum --quiet -c frozen_a.sha256 corridor.sha256 dominance.sha256 shield.sha256
export PROGRAM=shield27.py OPENBLAS_NUM_THREADS=1
bash run.sh shield 8 576 113270011 hold ref worst pair drop tail direct diff
python stats27.py shield
