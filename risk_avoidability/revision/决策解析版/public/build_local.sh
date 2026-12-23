#!/bin/bash
set -eo pipefail
cd "$U"
d=bb/pufferlib/ocean/drive
gcc -fPIC -shared -O3 -fopenmp -Ibb/pufferlib/ocean -I"$RAY/include" -I"$(python -c "import numpy;print(numpy.get_include())")" -I"$(python -c 'import sysconfig;print(sysconfig.get_path("include"))')" -I$d "$B/guarded.c" bb/inih-r62/ini.c -L"$RAY/lib" -lraylib -lm -o "$U/guarded.so"
