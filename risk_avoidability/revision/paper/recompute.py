from core import *
import replay as rp

def joint(part):
    es,os,pred,fut=zip(*part)
    return list(zip(batch(es,os,pred).astype(float),rp.sat_margin(es,os,fut,rp.T)))
if __name__=='__main__':
    rp.OUT=cache/'coherent'
    rp.OUT.mkdir(exist_ok=True)
    rp.evaluate=joint
    net=J.PredictorQTP(str(ROOT/'full_37.pt'))
    net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    for (ds,rid),spec in sorted(J.pool().items()):
        rp.run(ds,rid,spec,net,cal)
