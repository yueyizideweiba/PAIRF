set -eu
cd "$R"
run(){ python -u "$V/trial15c.py" "$@"; }
m=renewfreebgtailexchangecredit
case "$1" in
1|2|3|4|5) id=$((2942050+$1));label=blind15; if [ "$1" = 5 ];then id=725041;label=mild15; fi
run "$label" restart "$id" 768 hold tier renewfreesolo "$m" "${m}zero" renewfreebgtailexchangezero renewfreebgtail ;;
6) run final restart 514208 768 "$m" "${m}zero";run primary cross 966272 1024 "$m" "${m}zero"; run primary merge 966271 1024 "$m" "${m}zero" ;;
7) run primary resume 978013 1024 "$m" "${m}zero";run primary abort 966273 1024 "$m" "${m}zero";run primary cutbrake 966274 1024 "$m" "${m}zero" ;;
8) python -u "$V/unseen15c.py" fresh aware 21840577 1024 "$m" "${m}zero";python -u "$V/unseen15c.py" fresh occluded 21840577 1024 "$m" "${m}zero";;
9) run fresh signal,timid,hesitate 2023441 512 "$m" "${m}zero" ;;
esac
