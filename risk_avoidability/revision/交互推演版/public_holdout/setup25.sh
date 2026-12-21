export B="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export V=${V:-"$B/../public/prior/adapter"} U=${U:-/tmp/pub15} P=${P:-/tmp/pub15} R=${R:-"$(cd "$B/../../.." && pwd)"}
export PYTHONPATH="$B:$B/../public:$V:$R:$R/revision:$R/revision/paper:$R/..:$U:$U/libs" MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_WAIT_POLICY=PASSIVE
cd "$U";source setup.sh
export HOME25=${HOME25:-/dev/shm/pub27hold}
mkdir -p "$HOME25"/{raw,maps/validation,results}
cd "$HOME25"
for f in bb resources hf.json; do test -e "$f" || ln -s "$U/$f" "$f";done
export DRIVE_BINARIES_DATA_ROOT="$HOME25/maps"
export CUDA_VISIBLE_DEVICES=""
