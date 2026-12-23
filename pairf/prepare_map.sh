#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/closed"
bash py layout.py
bash py lanes.py
for branch in same extra margin; do
    for cache in Town05.npz Town05_lanes.npz; do
        ln -sfn "../closed/$cache" "../$branch/$cache"
    done
done
