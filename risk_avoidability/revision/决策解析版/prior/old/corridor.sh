set -eu
cd "$(dirname "$0")"
sha256sum --quiet -c frozen_a.sha256 corridor.sha256
export PROGRAM=corridor27.py OPENBLAS_NUM_THREADS=1
if [ "${1:-first}" = second ];then
 bash run.sh reserve 8 576 72901947 hold ref drop direct worst tail pair raw
 python stats27.py reserve
else
 bash run.sh swept 8 576 41361999 hold ref drop direct worst tail pair raw
 python stats27.py swept
fi
