set -eu
cd "$R"
run(){ python -u "$V/trial15.py" "$@"; }
case "$1" in
1|2|3|4) run confirm restart $((1674210+$1)) 768 hold tier renewfreezero renewfreebgtail renewfreesolo renewfreebg renewfreebgtailreset ;;
5) run final restart 514208 768 renewfreezero renewfreebgtail renewfreesolo renewfreebg; run primary cross 966272 1024 renewfreezero renewfreebgtail renewfreesolo ;;
6) run primary resume 978013 1024 renewfreezero renewfreebgtail renewfreesolo; run primary merge 966271 1024 renewfreezero renewfreebgtail ;;
7) run primary abort 966273 1024 renewfreezero renewfreebgtail;run primary cutbrake 966274 1024 renewfreezero renewfreebgtail ;;
8) python -u "$V/unseen15.py" fresh aware 21840577 1024 renewfreezero renewfreebgtail renewfreesolo;python -u "$V/unseen15.py" fresh occluded 21840577 1024 renewfreezero renewfreebgtail renewfreesolo ;;
9) run fresh signal,timid,hesitate 2023441 512 renewfreezero renewfreebgtail renewfreesolo ;;
esac
