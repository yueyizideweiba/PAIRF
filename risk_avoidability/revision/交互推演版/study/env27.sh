export Y="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" 
export X=${X:-$(dirname "$Y")/field25}
source "${V:-$(dirname "$Y")/field20}/env21.sh"
export PYTHONPATH="$Y:$X:$PYTHONPATH" MKL_NUM_THREADS=1
cd "$R"
