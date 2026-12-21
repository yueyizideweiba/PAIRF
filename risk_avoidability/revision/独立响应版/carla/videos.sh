#!/bin/bash
set -euo pipefail
OPENBLAS_NUM_THREADS=1 python visualize.py frames videos
for name in left occluded merge;do
 ffmpeg -loglevel error -threads 2 -filter_complex_threads 1 -i "$name.mp4" -filter_complex "fps=10,scale=864:-1:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3" -loop 0 -y "$name.gif"
done
