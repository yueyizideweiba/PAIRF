#!/bin/bash
set -euo pipefail
OPENBLAS_NUM_THREADS=1 python paired_view.py
ffmpeg -loglevel error -threads 2 -filter_complex_threads 1 -i timing.mp4 -filter_complex "fps=10,scale=900:-1:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3" -loop 0 -y timing.gif
