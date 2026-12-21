#!/bin/bash
# Build an isolated upstream installation. Requires GCC, CPython 3.12, NumPy, PyTorch 2.3 CUDA 12.1.
set -eu
: "${U:?choose a writable empty directory for the upstream simulator}"
B="$(cd "$(dirname "$0")" && pwd)"
export V="$B/adapter"
mkdir -p "$U"
cp "$B"/upstream/{fetch.py,setup.sh,build.sh,sources.json,external.sha256,deps15.sh} "$U/"
cd "$U"
gzip -dc "$B/upstream/tree.gz" > tree
gzip -dc "$B/upstream/hf.json.gz" > hf.json
python fetch.py
test -e ray.tgz || curl -fL --retry 3 https://github.com/raysan5/raylib/releases/download/5.5/raylib-5.5_linux_amd64.tar.gz -o ray.tgz
mkdir -p bb/inih-r62
for f in ini.c ini.h; do
 test -e "bb/inih-r62/$f" || curl -fL --retry 3 "https://raw.githubusercontent.com/benhoyt/inih/r62/$f" -o "bb/inih-r62/$f"
done
sha256sum -c external.sha256
tar xzf ray.tgz
bash deps15.sh
bash -e build.sh
for f in reader4 audit9 audit14;do bash -e "$V/$f.sh";done
test -e resources || ln -s "$PWD/bb/pufferlib/resources" resources
