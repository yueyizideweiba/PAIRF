#!/bin/bash
set -euo pipefail
work=${1:-/dev/shm/traffic32/shot}
for case in left middle crossing merge; do
    mkdir -p "camera/$case"
    for mode in normal one full; do
        base="$work/$case/$mode"
        if [ ! -s "$base.bgra" ]; then
            ./py simulate.py --film --out "$work" --cases show.json --names "$case" --modes "$mode"
        fi
        test "$(stat -c%s "$base.bgra")" -eq $((136 * 1136 * 1136 * 4))
        ffmpeg -loglevel error -y -threads 1 -f rawvideo -pix_fmt bgra -s 1136x1136 -framerate 20 -i "$base.bgra" -c:v libx264 -threads 2 -preset veryfast -crf 13 -pix_fmt yuv420p -movflags +faststart "camera/$case/$mode.mp4"
        cp "$base.json.gz" "camera/$case/$mode.json.gz"
    done
done
