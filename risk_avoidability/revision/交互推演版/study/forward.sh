set -eu
cd "$(dirname "$0")"
sha256sum --quiet -c frozen_a.sha256 corridor.sha256 dominance.sha256 approach.sha256 forward.sha256
export PROGRAM=forward27.py OPENBLAS_NUM_THREADS=1
bash run.sh forward 8 1152 19366733 hold ref worst pair drop tail direct diff
python stats27.py forward
