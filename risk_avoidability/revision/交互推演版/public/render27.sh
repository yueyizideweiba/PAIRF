#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
python film27.py
ffmpeg -loglevel error -y -threads 1 -i merge6387.mp4 -filter_complex_threads 1 -filter_threads 1 -vf 'scale=1080:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4' -loop 0 merge6387.gif
