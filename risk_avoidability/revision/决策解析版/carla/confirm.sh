set -euo pipefail
python confirm.py
sha256sum --quiet -c reserve.sha256
./py simulate.py --cases confirm.json --out before --modes full >before.log
./py react.py --cases confirm.json --out after --modes full direct noP >after.log
