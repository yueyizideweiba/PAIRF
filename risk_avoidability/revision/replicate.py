"""Secondary prediction evaluation with frozen weights; test reconstruction check on 12-15."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runs'))
from prepare import DOM,build,load,aligned,CACHE,ProcessPoolExecutor
from evaluate import infer, PredictorQTP, ROOT, DEVICE
from journal_baselines import Network
import torch
import pandas as pd
import numpy as np

if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(build,[(d,r) for r in [12,13,14,15,20,21,22,23] for d in range(4)]))
    rows=[]
    for split in [range(12,16),range(20,24)]:
        a=load(split);dom=a['ids'][:,0];gt=a['gt']
        for name in ['GRU','Transformer','full_37']:
            if name=='full_37':
                net=PredictorQTP(str(ROOT/'full_37.pt')).model.to(DEVICE)
                qt,l,*_=infer(net,split)
                paths=qt[...,1]
            else:
                net=Network(name).to(DEVICE).eval()
                net.load_state_dict(torch.load('runs/journal/'+name+'.pt',map_location=DEVICE,weights_only=False)['state'])
                with torch.no_grad():
                    pred=[net(torch.tensor(a['baseline'][i:i+256],device=DEVICE),torch.tensor(dom[i:i+256],device=DEVICE)) for i in range(0,len(dom),256)]
                    paths,l=[torch.cat(z).cpu().numpy() for z in zip(*pred)]
            dist=np.linalg.norm(paths-gt[:,None],axis=-1)
            top=dist[np.arange(len(dom)),l.argmax(1)]
            for i,ds in enumerate(DOM+('All',)):
                m=dom==i if i<4 else dom>=0
                rows.append(dict(start=split.start,model=name,ds=ds,n=m.sum(),ADE=top[m].mean(),
                                 minADE=dist[m].mean(-1).min(1).mean(),minFDE=dist[m,:,-1].min(1).mean(),
                                 MR2=(dist[m,:,-1].min(1)>2).mean()))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'replication.csv',index=False)
    print(df[df.ds=='All'])
