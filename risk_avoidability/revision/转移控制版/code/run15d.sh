set -eu
cd "$R"
m=renewfreebgtailexchange
case "$1" in
1|2|3|4|5) id=$((2942050+$1));label=blind15; if [ "$1" = 5 ];then id=725041;label=mild15; fi
python -u "$V/trial15c.py" "$label" restart "$id" 768 "$m" ;;
6) python -u "$V/trial15c.py" final restart 514208 768 "$m" "${m}zero" ;;
7) python -u "$V/trial15c.py" primary resume 978013 1024 "$m" "${m}zero" ;;
8) python -u "$V/unseen15c.py" fresh aware 21840577 1024 "$m" "${m}zero" ;;
esac
