export OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1
python $V/lock4.py $V/stress4.lock $V/{loop4,loop,conditional}.py
python $V/loop4.py 512 911640 merge,cross,abort,cutbrake idm brake oldnopair oldpair nopair pair
