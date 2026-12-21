set -e
cd "$R"
export OMP_THREAD_LIMIT=1
for scenario in merge cross resume cutbrake abort;do
 case "$scenario" in merge) seed=966271;; cross) seed=966272;; resume) seed=978013;; cutbrake) seed=966274;; abort) seed=966273;; esac
 python -u $V/traffic14r.py primary $scenario $seed 1024 resid >$W/rp$scenario 2>&1 &
done
wait
for scenario in aware occluded;do
 python -u $V/unseen14r.py fresh $scenario 21840577 1024 resid >$W/rf$scenario 2>&1 &
done
for scenario in signal timid hesitate;do
 case "$scenario" in signal) seed=2023441;; timid) seed=2023442;; hesitate) seed=2023443;; esac
 python -u $V/traffic14r.py fresh $scenario $seed 512 resid >$W/rf$scenario 2>&1 &
done
wait
