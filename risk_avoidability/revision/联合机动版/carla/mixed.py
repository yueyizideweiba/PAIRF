"""Wider range of initial phases. No future collision labels used."""
from grid import *
import numpy as np
def build():
    rng=np.random.default_rng(8173);out={}
    for name in ['left','crossing','merge','middle']:
        x=rng.permutation([-10.,-7.,-3.,3.,7.,10.])
        for j,(d,off) in enumerate(zip([-.72,-.42,-.20,.20,.42,.72],x)):
            u=rng.uniform(-.6,.6)
            if name=='left':c=cut(28,12+u,2.1+d,off,branch='oppL')
            if name=='crossing':c=cut(28,12+u,1.85+d,off)
            if name=='merge':c=merge(30,13+u,1.6+d,off)
            if name=='middle':c=stopped(32+d*8,14+u,lead=13.5+4*d,offset=off)
            c.update(law=['idm','safe','acc'][j%3],delay=[0]+rng.integers(7,15,5).tolist())
            out[name+str(j)]=camera(name,c)
    return out
if __name__=='__main__':Path('mixed.json').write_text(json.dumps(build(),indent=1))
