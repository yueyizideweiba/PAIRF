set -euo pipefail
for stage in mixed confirm study diagnostic; do
    ./py guard.py --cases "$stage.json" --out "guard_$stage" --modes full > "guard_$stage.log"
done
