set -e
python $V/lock4.py $V/confirm4.lock $V/{assist4,burden4,conditional,loop}.py $V/confirm4.sh
python $V/assist4.py 1024 966271 merge,cross,abort,cutbrake brake nopair pair assist
