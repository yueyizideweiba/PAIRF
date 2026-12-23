set -eu
./py extra.py --cases confirm.json --out after --modes reduced gated full > after.log
./py extra.py --cases study.json --out previous --modes reduced gated full > previous.log
