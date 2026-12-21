set -eu
cd "$R"
m=renewfreebgtailexchange
for s in tight half hard reset flat;do
 python -u "$V/trial15c.py" final restart 514208 768 "${m}$s" &
done
wait
