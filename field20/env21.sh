export V="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export R=${R:-/opt/pairf/risk_avoidability} U=${U:-/tmp/pub15}
export T="$V" PAIR_MAIN="$V/inputs/main" PAIR_PREVIOUS_SITE="$V/inputs/site"
export PAIR_SITE="$V/sites" PAIR_SCENES="$V/scenes" TUM_SRC="$V/third_party/tum/src"
export PYTHONPATH="$V:$R:$R/revision:$R/revision/paper:$R/..:$U:$U/libs"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
