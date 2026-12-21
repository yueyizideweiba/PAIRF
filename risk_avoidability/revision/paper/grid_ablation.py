"""Isolate path dependence and deterministic centers on the same translated origins."""
import numpy as np
import pandas as pd
import pickle
from benchmark import files,tmp,out,measure,replay_grid,overlap,inputs,quadrature,SimpleNamespace


def run():
    spatial=pd.read_csv(out/'spatial.csv',float_precision='round_trip')
    g=np.stack(np.meshgrid(np.arange(-30,31),np.arange(-12,13)),-1).reshape(-1,2)
    for path in files():
        ds,rid,rows=pickle.loads((tmp/path.stem).read_bytes())
        cases={(e,r['frame']):pp for e,r,pp in rows}
        for idx,row in spatial[(spatial.ds==ds)&(spatial.r==rid)].iterrows():
            parts=cases[row.e,row.f]
            es,os,pr,_,_=zip(*parts)
            s,R=inputs(es,os,pr)
            c=SimpleNamespace(obj=es[0],center=np.array(es[0].position),cur=dict(enumerate(os)),ids=range(len(os)))
            valid=~overlap(c,R[0],g)
            y=replay_grid(parts,R[0],g[valid])
            assert y.sum()==row.positives and valid.sum()==row.free
            if not y.any() or y.all():
                continue
            det=s[:,:1].copy()
            det[..., [2,3,6,15]]=0.
            center=1-(1-quadrature(det,g[valid],32)[:,0].clip(0,1).astype(float)).prod(0)
            marginal=s[:,0].transpose(0,2,1,3)[:,:,:,None,:]
            q=quadrature(marginal,g[valid]).clip(0,1)
            peak=(1-(1-q.astype(float)).prod(0)).max(0)
            for key,score in [('centers',center),('peak',peak)]:
                spatial.loc[idx,[key+'_ap',key+'_recall']]=measure(y,score)
        print(ds,rid,flush=True)
    spatial.to_csv(out/'spatial.csv',index=False)

if __name__=='__main__':
    run()
