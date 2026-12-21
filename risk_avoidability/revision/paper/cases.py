"""Export matched observations and recompute fields from the original held-out windows."""
import sys, pickle
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parents[1])]
from replay import *
from experiments.viz import background as BG
import pandas as pd
cache=here/'cache'
cache.mkdir(exist_ok=True)
def extract(ds,rid,e,f,net,cal):
    data=json.loads((OUT/f'{ds}_{rid}.json').read_text())['cases']
    series=next(c['rows'] for c in data if c['ego']==e and any(v['frame']==f for v in c['rows']))
    row=next(v for v in series if v['frame']==f)
    tr,cur=J.read(ds,rid,range(f-75,f+76))
    ids=row['ids']
    pred=J.predict(net,ds,tr,cur,[(f,i) for i in ids+[e]],cal)
    pred={i:pred[f,i] for i in ids+[e]}
    ego=cur[f][e]
    exz,yaw=geometry([ego])
    print(ds,rid,e,f,ids,'a',row['selected']*2,'u',row['unguarded']*2,'W',choose(row['pair'])['risk'].max(0).round(4))
    for i in [e]+ids:
        s=cur[f][i]
        print(i,s.cls,np.round(s.position,1),np.round(s.velocity,1),np.round(s.dimensions,2),np.round(np.array(row['pair'])[:,:,ids.index(i)].max(0),4) if i!=e else '')
    print('sat',np.array(row['sat']).sum(axis=0))
    name={21:'transfer',23:'switch'}.get(rid,ds)
    with open(cache/(name+'.pkl'),'wb') as fp:
        pickle.dump(dict(ds=ds,rid=rid,e=e,f=f,tr=tr,cur=cur[f],pred=pred,ids=ids,row=row,series=series,exz=exz[0],yaw=yaw[0]),fp)

if __name__=='__main__':
    if 'extract' in sys.argv:
        net=J.PredictorQTP(str(ROOT/'full_37.pt'))
        net.model.to(J.device)
        cal=J.CF.load(str(ROOT/'region.json'))
        for ds in ['inD','rounD','highD','exiD']:
            q=np.load(ROOT/f'map_{ds}.npz')
            extract(ds,int(q['rid']),int(q['ego']),int(q['frame']),net,cal)
        extract('rounD',21,556,21249,net,cal)
        extract('rounD',23,77,3583,net,cal)
