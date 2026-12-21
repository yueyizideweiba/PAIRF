set -eu
cd "$R"
m=renewfreebgtailexchange
for i in 1 2; do
 for kind in resume restart;do
   s=$((7631420+i)); if [[ $kind == resume ]]; then s=$((s+10)); fi
   (
   python -u "$V/trial15c.py" balance "$kind" $s 768 hold "$m" "${m}zero"
   python -u "$V/regret15.py" balance "$kind" $s 768
   ) &
 done
done
wait
