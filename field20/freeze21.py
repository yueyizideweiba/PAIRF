"""Ego primacy: reserve the unique steering opportunity for an ego-requested steering action."""
import refit21
from pulse21 import *
import reserve21,unseen21
from suite21 import main,extra
refit21.rank=reserve21.rank
orig=(a.trial17,a.unseen17)
# New replication entries are independent draws. They do not represent a new city.
verify=[('fresh',k,9187921+317*j,1152) for j,k in enumerate(['cautious','queue','commit','watch','reveal','courtesy','resume','restart','aware','cross'])]
groups=verify+main+extra+[('hidden',*t) for t in unseen21.plan]
policies='bufferreserve bufferreserveplain bufferreserveraw'.split()
def select_environment(k):
    if k in unseen21.scenes:
        m=unseen21.environment()
        a.trial17=a.unseen17=m
    else:a.trial17,a.unseen17=orig
if __name__=='__main__':
    for tag,kind,s,n in groups[int(sys.argv[1])::int(sys.argv[2])]:
        select_environment(kind)
        run(tag,kind,s,n,policies+(['hold','solo'] if tag=='fresh' else []))
