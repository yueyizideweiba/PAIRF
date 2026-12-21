#!/usr/bin/env bash
# Preflight for the read-only replay entry with a fresh manifest.
set -euo pipefail
cd "$(dirname "$0")"
find . -type f ! -name checksums.sha256 ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > checksums.sha256
bash reproduce27.sh
