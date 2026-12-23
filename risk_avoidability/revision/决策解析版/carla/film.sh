set -euo pipefail
f=$(mktemp -d)
for n in "${@}";do
 ./py simulate.py --film --cases show.json --names "$n" --out "$f" --modes brake one full
 bash transcode.sh "$f/$n" "camera/$n"
done
