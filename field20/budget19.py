"""Exploratory fallback for high residual ego risk. Precedence over background risk.
No response labels, private information or outcomes read by policy."""
from batch17 import run
import sys,inspect,guard17,ast
from cohort17 import plan
from pathlib import Path
source=inspect.getsource(guard17.rank)
line="    if 'solo' in mode:k=r"
assert source.count(line)==1
source=source.replace(line,line+"""
    k=np.where(F[i,r]>.05,r,k)""")
exec(source,vars(guard17))
extra=ast.literal_eval(next(l for l in Path(__file__).with_name('time18.py').read_text().splitlines() if l.startswith('jobs='))[5:])
jobs=[('test17',*p) for p in plan]+[('extra18',k,s,1536) for k,s in extra]
# No overlap with either diagnostic sample. Three response patterns from the high-risk cross-traffic trials.
jobs += [('proxy19',k,s,1024) for k,s in [('restart',8635327),('occluded',8635339),('resume',8635347),('aware',8635361)]]
if __name__=='__main__':
 for name,k,s,n in jobs[int(sys.argv[1])::int(sys.argv[2])]:
    modes=(['hold','renew17solo','renew17resplain','renew17res'] if name=='proxy19' else [])+['renew17resbudget','renew17resplainbudget']
    run(name,k,s,n,modes)
