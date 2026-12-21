set -eu
cd "$(dirname "$0")"
sha256sum --quiet -c frozen_a.sha256 corridor.sha256 dominance.sha256 priority.sha256
export PROGRAM=priority27.py OPENBLAS_NUM_THREADS=1
bash run.sh priority 8 576 54265193 hold ref worst pair drop tail direct diff
python stats27.py priority
