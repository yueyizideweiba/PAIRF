"""Budget on the opportunity cost of reducing transfer. Optional extension after analysis of direct resume."""
import numpy as np
from choice15c import choose15 as choose
def limit(F,valid,mid,cost,base,N,P,mode,eps=.05,cap=.02):
    off=mode+'zero' if 'zero' not in mode else mode
    a,r=choose(F,valid,mid,cost,base,N,P,off,eps,cap)
    j=F+cost+N
    # An action whose excess loss exceeds epsilon cannot displace the optimum.
    # Equivalent to a barrier added to P on that action only.
    penalty=np.where(j<=np.take_along_axis(j,a[:,None],1)+eps+1e-12,P,1e3)
    k,r1=choose(F,valid,mid,cost,base,N,penalty,mode,eps,cap)
    assert np.all(r1==r) and (np.take_along_axis(j,k[:,None],1)<=np.take_along_axis(j,a[:,None],1)+eps+1e-11).all()
    return k,r

if __name__=='__main__':
    import model15c,sys
    model15c.choose15=limit
    from trial15c import job
    label,kind,seed,n=sys.argv[1:]
    job(label,kind,int(n),int(seed),'renewfreebgtailexchangeregret')

