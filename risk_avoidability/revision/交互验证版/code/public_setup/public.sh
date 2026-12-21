#!/usr/bin/env bash
# Run in a dedicated empty scratch directory U. Export absolute paths U and V first.
set -eo pipefail
: "${U:?set scratch directory}" "${V:?set source path}"
mkdir -p "$U"; cd "$U"
cp "$V"/public_setup/{tree,fetch.py,setup.sh,build.sh,hf.json,external.sha256,sources.json} .
python "$V/lock4.py" "$V/public4.lock" "$V"/{bench4.py,maps4.py,input4.txt,policy4.py,trial4.py,reader4.c}
python fetch.py
if [[ ! -f ray.tgz ]]; then
  curl -fL --retry 3 https://github.com/raysan5/raylib/releases/download/5.5/raylib-5.5_linux_amd64.tar.gz -o ray.tgz
fi
mkdir -p bb/inih-r62
for f in ini.c ini.h;do
  test -f "bb/inih-r62/$f" || curl -fL --retry 3 "https://raw.githubusercontent.com/benhoyt/inih/r62/$f" -o "bb/inih-r62/$f"
done
sha256sum -c external.sha256
tar xzf ray.tgz
source setup.sh
export PYTHONPATH="$PWD:$V:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
bash -e build.sh
bash -e "$V/reader4.sh"
python -c 'import reader'
python "$V/womd4.py" >get.log
sort -n get.log |cmp - "$V/input4.txt"
python "$V/maps4.py" >maps.log
test "$(find maps/validation -name 'map_*.bin'|wc -l)" -eq 352
bash "$V/pool4.sh" 0 352 5 idm pdm ppo idm hybrid field joint
bash "$V/pool4.sh" 32 128 4 ppo pdm hybrid field joint
test "$(find log -name '*.json'|wc -l)" -eq 2496
python "$V/match4.py"
python "$V/report4.py" --save
mkdir -p trace/log
cd trace
for item in bb raw maps setup.sh reader.so raylib-5.5_linux_amd64 libs;do
  if ! test -L "$item"; then ln -s "../$item" "$item"; fi
done
SAVE_EP=1 bash "$V/pool4.sh" 32 352 5 idm field joint
test "$(find log -name '*.npz'|wc -l)" -eq 620
cd ..
python "$V/clear4.py"
