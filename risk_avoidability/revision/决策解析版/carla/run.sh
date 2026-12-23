set -euo pipefail
./py simulate.py --cases frozen.json --out tests --modes brake one noP direct full > tests.log
./py simulate.py --cases show.json --out demonstrations --modes brake one noP direct full > demonstrations.log
