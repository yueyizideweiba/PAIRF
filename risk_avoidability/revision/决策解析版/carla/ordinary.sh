set -euo pipefail
sha256sum --quiet -c ordinary.sha256
./py simulate.py --cases ordinary.json --out ordinary --modes full >ordinary.log
./py react.py --cases ordinary.json --out cautious --modes full >cautious.log
