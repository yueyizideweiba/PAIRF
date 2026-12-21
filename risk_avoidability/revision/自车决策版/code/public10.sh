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
python "$V/womd9.py" >get9.log
sort -n get9.log |cmp - "$V/input9.txt"
python "$V/maps4.py" >maps.log
mkdir -p log
# The PPO constructor uses unrelated maps for dimension probing only.
# An explicitly excluded copy of the first validation input can stand in for these.
for ((k=0;k<600;k++));do
 m=$(printf 'maps/validation/map_%06d.bin' "$k")
 [[ -e "$m" ]] || ln -s map_000672.bin "$m"
done
for i in 672 888; do
 python "$V/screen9.py" "$i" $(( i==672 ? 888 : 1632 ))
 for bg in idm ppo; do
  bash "$V/pool9.sh" 4 "$i" "$bg" hybrid ppo conditioned_normal pdm legacy full removed direct9
  bash "$V/pool9.sh" 1 "$i" "$bg" smart
  bash "$V/pool10.sh" 4 "$i" "$bg" protect solo mean flow
 done
done
python - <<'PY'
import json,gzip,os
from pathlib import Path
files=sorted(Path("log").glob("*.json"))
assert len(files)==2808
rows=[json.loads(f.read_text()) for f in files]
assert len({(e["j"],e["method"],e["bg"]) for e in rows})==len(rows)
with gzip.open(Path(os.environ["V"])/"study/nine/trials.jsonl.gz","wt") as out:
 for row in rows:print(json.dumps(row),file=out)
PY
python "$V/exposure_cases10.py"
python "$V/audit10.py"
