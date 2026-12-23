set -eu
export CARLA_ROOT=${CARLA_ROOT:-/opt/carla}
source env.sh
python fetch.py
python fetch10.py
python read_data.py
(cd confirm && PYTHONPATH=.. python ../prepconf.py)
python external_prepare.py
"$CARLA_ROOT/py37/bin/python" geo.py
"$CARLA_ROOT/py37/bin/python" routes.py
bash run38.sh
(cd third && ln -sfn ../external/tracks tracks && ln -sfn ../geo geo && for p in ../{method,margin,evaluate,timely,aggregate,road_fit,road_data,detection,surface}.py ../{run38.sh,env.sh,map37.pt,gap.cpp};do ln -sfn "$p" "$(basename "$p")";done && bash run38.sh)
python lane_check.py
python geometry.py
python viewer.py --video
