from pathlib import Path
import pickle
import unseen as u
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
dst=base/'sites';dst.mkdir(exist_ok=True)
def main():
    net=u.J.PredictorQTP(str(u.ROOT/'full_37.pt'));net.model.to(u.J.device)
    cal=u.J.CF.load(str(u.ROOT/'region.json'))
    import os
    old=Path(os.environ.get("PAIR_PREVIOUS_SITE",u.work));u.work=dst
    for f in sorted(old.glob('*_*')):
        ds,r,before=pickle.loads(f.read_bytes())
        if ds!='highD':
            (dst/f.name).write_bytes(f.read_bytes())
            continue
        u.run(ds,6,r,net,cal)
        _,_,after=pickle.loads((dst/f.name).read_bytes())
        k=lambda rows:{(e,z['frame'],tuple(z['ids'])) for e,z,p in rows}
        assert all(p[0][0].cls=='car' for e,t,p in after)
        print(ds,r,len(before),len(after),'dropped',len(k(before)-k(after)),'added',len(k(after)-k(before)),flush=True)
if __name__=='__main__':main()
