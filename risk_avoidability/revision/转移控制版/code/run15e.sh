set -eu
cd "$R"
m=renewfreebgtailexchange
case "$1" in
1|2|3|4|5) id=$((2942050+$1));label=blind15; if [ "$1" = 5 ];then id=725041;label=mild15; fi
python -u "$V/trial15e.py" "$label" restart "$id" 768 "${m}creditnopen" renewfreezero ;;
esac
