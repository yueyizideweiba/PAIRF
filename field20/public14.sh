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
export W="$U" OMP_THREAD_LIMIT=1 OMP_WAIT_POLICY=PASSIVE
bash -e "$V/audit9.sh"
[[ -e resources ]] || ln -s "$PWD/bb/pufferlib/resources" resources
bash -e "$V/audit14.sh"
python "$V/fetch14.py" >get14.log
tail -n+2 get14.log|sort -n | cmp - <(tail -n+2 "$V/input14.txt"|sort -n)
python "$V/maps14.py" >maps14.log
mkdir -p log log14
for ((k=0;k<600;k++));do
 m=$(printf 'maps/validation/map_%06d.bin' "$k")
 [[ -e "$m" ]] || ln -s map_001632.bin "$m"
done
python "$V/screen9.py" 1632 2592
for bg in idm ppo;do
 bash "$V/pool14.sh" 2 1632 "$bg" hybrid ppo conditioned_normal pdm
 bash "$V/pool14.sh" 1 1632 "$bg" smart
 bash "$V/pool10.sh" 1 1632 "$bg" protect
done
bash "$V/matched14.sh" 8
python "$V/evaluate14.py" public pack
