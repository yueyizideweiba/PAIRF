#!/usr/bin/env bash
set -euo pipefail
folder="$1"
out="$2"
mkdir -p "$out"
for m in brake one full; do
  test "$(stat -c%s "$folder/$m.bgra")" -eq $((136 * 1136 * 1136 * 4))
  ffmpeg -loglevel error -y -threads 1 -f rawvideo -pix_fmt bgra -s 1136x1136 -framerate 20 -i "$folder/$m.bgra" -c:v libx264 -threads 2 -preset veryfast -crf 13 -pix_fmt yuv420p -movflags +faststart "$out/$m.mp4"
  cp "$folder/$m.json.gz" "$out/"
  unlink "$folder/$m.bgra"
done
