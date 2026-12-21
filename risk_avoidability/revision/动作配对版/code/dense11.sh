set -e
cd "$R"
for mode in occluded aware; do
 for pol in solo mean protect independent;do
    python -u "$V"/dense11.py dense "$mode" 2718346 1536 "$pol" &
 done
done
wait
