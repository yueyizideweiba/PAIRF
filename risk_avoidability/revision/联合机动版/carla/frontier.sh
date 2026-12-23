set -eu
for stage in study confirm diagnostic; do
    ./py frontier.py --cases "$stage.json" --out "efficient_$stage" --modes full > "efficient_$stage.log"
done
