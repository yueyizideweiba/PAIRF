set -eu
./py extra.py --out diagnostic --cases diagnostic.json --modes reduced gated full > diagnostic.log
./py rerun.py --out original_check --cases diagnostic.json --modes full > original_check.log
