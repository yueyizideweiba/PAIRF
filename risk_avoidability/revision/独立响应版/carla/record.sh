#!/bin/bash
set -euo pipefail
port=${PORT:-26892}
folder=${1:-/dev/shm/road30/again}
sha256sum -c frozen.sha256
mkdir -p "$folder" camera
for case in left0 occluded0 merge0
do
 for mode in 111full
 do
    stem="$folder/$case/$mode"
    mkdir -p "camera/$case"
    if [ -f "camera/$case/$mode.mp4" ]; then continue;fi
    if [ ! -f "$stem.bgra" ] || [ "$(stat -c %s "$stem.bgra")" != "1730027520" ]; then
     ./py film_sim.py --port "$port" --cases pilot.json --names "$case" --film --out "$folder" --modes "$mode"
    fi
    cp "$stem.json.gz" "camera/$case/"
    ffmpeg -loglevel error -threads 2 -f rawvideo -pix_fmt bgra -s 1248x960 -framerate 20 -i "$stem.bgra" -threads 2 -vcodec libx264 -crf 14 -preset veryfast -pix_fmt yuv420p -movflags +faststart -y "camera/$case/$mode.mp4"
    rm "$stem.bgra"
 done
done
