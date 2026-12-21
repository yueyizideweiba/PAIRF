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
bash -e "$V/pairs5.sh"
python -c 'import pairs5'
python "$V/lock4.py" "$V/public5.lock" "$V"/{public5.py,pairs5.c,fast5.py,input5.txt,pool5.sh}
python "$V/womd5.py" >get5.log
sort -n get5.log |cmp - "$V/input5.txt"
python "$V/maps4.py" >maps.log
test "$(find maps/validation -name 'map_*.bin'|wc -l)" -eq 320
bash "$V/pool5.sh" 352 672 8 idm hybrid graph node response ppo conditioned_normal pdm
bash "$V/pool5.sh" 352 512 7 ppo hybrid graph node response ppo conditioned_normal pdm
export OMP_THREAD_LIMIT=1 OMP_WAIT_POLICY=PASSIVE
python "$V/smart5.py" 352 672 1 idm smart >smart_idm.log
python "$V/smart5.py" 352 512 1 ppo smart >smart_ppo.log
test "$(find log -name '*.json'|wc -l)" -eq 3840
python "$V/analysis5.py" log idm 320
python "$V/analysis5.py" log ppo 160
python "$V/results8.py"
