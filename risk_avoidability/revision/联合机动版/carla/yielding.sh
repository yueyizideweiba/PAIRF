set -euo pipefail
./py frontier.py --cases yielding.json --out yielding --modes full > yielding.log
./py guard.py --cases yielding.json --out guard_yielding --modes gated reduced full > guard_yielding.log
