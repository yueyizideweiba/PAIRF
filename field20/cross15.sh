set -eu
cd "$R"
m=renewfreebgtailexchange
for t in center mutual;do
 for s in 6118641 6118642;do
  python -u "$V/cross15.py" shifted "$t" "$s" 768 hold "$m" "${m}zero" renewfreesolo tier &
 done
done
wait
