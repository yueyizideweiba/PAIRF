set -e
cd "$R"
for kind in occluded aware;do
 for pol in solo protect mean guard hold;do
 python -u "$V"/reserve10.py reserve "$kind" 2110705 1536 "$pol" &
 done
done
wait
