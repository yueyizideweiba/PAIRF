"""Controlled ablations on identical main initial states, no policy-specific fits.
Only membership in the feasible set changes. We keep each reference and cost unchanged."""
import inspect, sys
from batch17 import run
from cohort17 import plan
import guard17
src=inspect.getsource(guard17.rank)
line="    ok=scope&~hard&(F<=F[i,r,None])"
assert src.count(line)==1
src=src.replace(line,line+"""
    if 'nocap' in mode:ok=scope&~hard
    if 'nohard' in mode:ok=scope&(F<=F[i,r,None])
    if 'noguard' in mode:ok=scope.copy()""").replace(" and (F[i,k]<=F[i,r]).all()","")
exec(src,vars(guard17))
if __name__=='__main__':
    for k,s,n in plan[int(sys.argv[1])::int(sys.argv[2])]:
        run('test17',k,s,n,['renew17res'+m for m in ['noguard','nohard','nocap','cover']])

