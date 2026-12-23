"""Unseen cross-traffic arrival combinations with side vehicles at different phases."""
from grid import *
import numpy as np
def build():
    rng=np.random.default_rng(77591)
    out={}
    for n in ('left','crossing'):
        offs = rng.permutation(np.arange(-7.,9.,2.)).tolist()
        for i,off in enumerate(offs):
            dt,ds = rng.uniform(-.55,.55,2)
            c=cut(28+rng.uniform(-1.2,1.2),12+ds,(2.1 if n=='left' else 1.85)+dt,off,
                  branch='oppL' if n=='left' else 'cross')
            c.update(law=['idm','safe','acc'][i%3], delay=[0]+rng.integers(6,16,5).tolist())
            out[n+str(i)]=camera(n,c)
    return out
if __name__=='__main__':Path('yielding.json').write_text(json.dumps(build(),indent=1))
