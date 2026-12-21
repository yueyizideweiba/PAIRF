#!/bin/bash
set -euo pipefail
n="${1:-/dev/shm/road30/test}"
sha256sum -c frozen.sha256
test ! -e "$n"
./py simulate.py --cases test.json --out "$n" --modes 000full 001full 010full 011full 100full 101full 110full 111full 111ego 111noP 111direct
