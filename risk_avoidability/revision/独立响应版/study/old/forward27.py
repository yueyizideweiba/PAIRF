"""Execute the history gate online. The first 41 frames never change and
the simulator never exposes scenario labels or latent parameters to policy."""
import sys, numpy as np
import dominance27 as guards
from approach27 import intervention
import corridor27 as c
b=c.b
def init():
    b.metrics=guards.comparisons
    b.rank=guards.admissible
    c.activate()
    factory=b.s.closure
    def controller(warm,mem):
        solver=factory(warm,mem)
        def choose(obs,poses,valid,pol,prefix):
            if pol=='renew17ref':return solver(obs,poses,valid,pol,prefix)
            use=intervention(prefix[:,:41])
            selected,labels=solver(obs,poses,valid,pol,prefix)
            # Entries 0 and 1 are the ego-only action from exactly the same
            # observed prefix. Do not call the simulator for its counterfactual.
            assert np.array_equal(labels[:,0],labels[:,1])
            ids=(~use)
            selected[ids]=labels[ids,0].astype(int)
            labels[ids,3]=labels[ids,2]
            return selected,labels
        return choose
    b.s.closure=controller
if __name__=='__main__':
    init()
    tag,part,parts,n,seed,*modes=sys.argv[1:]
    assert modes=='hold ref worst pair drop tail direct diff'.split()
    for j,k in enumerate(c.KINDS[:8]):
        if j%int(parts)==int(part):
            b.s.run(tag,k,int(seed)+761*j,int(n),True,modes)
