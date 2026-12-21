set -e
cd "$R"
# Prespecified mechanisms and independent initial states. Each policy sees only past measurements.
for part in restart:411652 resume:411653 cross:411654;do
  kind=${part%%:*}; seed=${part#*:}
  python -u "$V/challenge14.py" locked "$kind" "$seed" 768 hold solo14 nop tier guard14 >"$W/locked$kind" 2>&1 &
done
wait
