#!/bin/bash
set -euo pipefail
sha256sum -c frozen.sha256
out=${1:-/dev/shm/road30/adverse}
mkdir -p "$out" example/left1
for m in 101full 111full; do
 ./py film_sim.py --port 26892 --cases test.json --names left1 --modes "$m" --film --out "$out"
 cp "$out/left1/$m.json.gz" "example/left1/"
 ffmpeg -loglevel error -threads 2 -f rawvideo -pix_fmt bgra -s 1248x960 -framerate 20 -i "$out/left1/$m.bgra" -threads 2 -vcodec libx264 -crf 14 -preset veryfast -pix_fmt yuv420p -movflags +faststart -y "example/left1/$m.mp4"
 rm "$out/left1/$m.bgra"
done
