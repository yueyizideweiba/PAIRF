set -eu
cd "$R"
m=renewfreebgtailexchange
run(){ python -u "$V/trial15c.py" "$@"; }
case "$1" in
1|2|3|4) id=$((4435700+$1));run test15 restart "$id" 768 hold "$m" "${m}zero" renewfreesolo tier ;;
5) run primary cross 966272 1024 "$m" "${m}zero";run primary merge 966271 1024 "$m" "${m}zero" ;;
6) run primary abort 966273 1024 "$m" "${m}zero";run primary cutbrake 966274 1024 "$m" "${m}zero" ;;
7) python -u "$V/unseen15c.py" fresh occluded 21840577 1024 "$m" "${m}zero" ;;
8) run fresh signal,timid,hesitate 2023441 512 "$m" "${m}zero" ;;
esac
