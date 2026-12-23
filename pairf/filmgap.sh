set -eu
for token in orig trial;do
 if [[ "$token" == "orig" ]];then path=closed;else path=margin;fi
 sed -e "s@W\\\"/closed@W\\\"/$path@g" -e "s@W/all.json@W/close.json@g" -e "s@W/camera@W/closecam/$token@g" film.sh > "$token.sh"
 bash "$token.sh" 'close_middle31 lean' >"$token.log" 2>&1
done
