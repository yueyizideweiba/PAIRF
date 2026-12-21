source setup.sh
dest=bb/pufferlib/ocean/drive
gcc -fPIC -shared -O3 -fopenmp -Ibb/pufferlib/ocean -I"$RAY/include" -I$(python -c "import numpy;print(numpy.get_include())") -I$(python -c 'import sysconfig;print(sysconfig.get_path("include"))') $dest/binding.c bb/inih-r62/ini.c -L"$RAY/lib" -lraylib -lm -o $dest/binding.so >cc.log 2>&1;tail -12 cc.log
python -c 'from pufferlib.ocean.drive.drive import save_map_binary; from pufferlib.planning.registry import create_ego_planner'
