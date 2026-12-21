set -e
cd "$R"
python -u $V/trace14.py >$W/trace 2>&1 &
for pol in 'hold solo14' 'nop tier' 'protect resid';do
 python -u $V/challenge14.py final restart 514208 768 $pol >$W/debut${pol%% *} 2>&1 &
done
python -u $V/var14.py dev resume 345553 384 tier cap0 cap4 a40 a100 >$W/w1 2>&1 &
python -u $V/var14.py dev resume 345553 384 v10 v50 short long >$W/w2 2>&1 &
wait
