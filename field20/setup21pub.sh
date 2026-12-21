export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$V:$R:$R/revision:$R/revision/paper:$R/..:$U:$U/libs"
export PUB21=${PUB21:-/dev/shm/pub21}
mkdir -p "$V/study/x21pub" "$PUB21"/{raw,maps/validation,results}
cd "$U"; source setup.sh
cd "$PUB21"
for f in bb resources hf.json; do test -e "$f" || ln -s "$U/$f" "$f";done
export DRIVE_BINARIES_DATA_ROOT="$PUB21/maps"
