source setup.sh
dest=bb/pufferlib/ocean/drive
gcc -fPIC -shared -O3 -fopenmp -Ibb/pufferlib/ocean -I"$RAY/include" -I$(python -c "import numpy;print(numpy.get_include())") -I$(python -c 'import sysconfig;print(sysconfig.get_path("include"))') -I$dest $V/audit14.c bb/inih-r62/ini.c -L"$RAY/lib" -lraylib -lm -o audit14.so >cc14.log 2>&1;tail -12 cc14.log
