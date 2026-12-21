set -eu
export V="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$V"; sha256sum -c study/x21pub/frozen.sha256
if [ "${1-}" = '--simulate' ];then
    : "${R:?R is the risk_avoidability root}" "${U:?U is the prepared BehaviorBench environment}"
    export R U LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
    sha256sum -c study/x21pub/adapter.sha256
    source "$V/setup21pub.sh"
    (cd "$U";sha256sum -c "$V/study/x21pub/external.sha256")
    python "$V/fetch21pub.py"
    python "$V/screen21pub.py"
    for run in reference test smart;do
        python "$V/runner21pub.py" "$run" idm ppo
    done
    python "$V/traffic21pub.py"
    python "$V/summary21pub.py"
    python "$V/trace21pub.py"
    python "$V/traffic21pub.py" --summary
else
    sha256sum -c study/x21pub/data.sha256 --quiet
    python "$V/summary21pub.py" --replay
    python "$V/traffic21pub.py" --replay
    python "$V/trace21pub.py" --replay
fi
python "$V/gaps21pub.py"
