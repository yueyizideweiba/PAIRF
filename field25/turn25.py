"""Only replace an already requested turn. No new braking on an ego-maintain tick."""
import study25 as s, numpy as np,sys
from experiments.solver.pairf_history import follower_evidence
s.prev.compatible=lambda prefix:follower_evidence(prefix).accepted
s.suites['turn']=[(k,7291021+251*j,1536,True) for j,k in enumerate(s.BASE+s.SHIFT+s.NEW)]
base=s.reselect
def rank(F,e,h,w,*args,mode,**kwargs):
    if variant.endswith('tailraw'):
        mode='tail';h=np.zeros_like(h)
    z=base(F,e,h,w,*args,mode=mode,**kwargs)
    if variant=='adaptfull':return z
    k=np.where(z.ego>=4,z.chosen,z.ego)
    return type(z)(z.ego,k,z.eligible,z.common,z.increment)
s.reselect=rank
old=s.policy
def policy(*args):
    global variant
    variant=args[-1]
    return old(*args)
s.policy=policy
if __name__=='__main__':
    tag,part,parts=sys.argv[1:4]
    for entry in s.suites[tag][int(part)::int(parts)]:
        s.run(tag,*entry,'hold ref adaptfull adapt adaptdrop adaptraw adapttailraw'.split())
