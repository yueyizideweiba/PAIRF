"""Full replay sensitivity on frozen candidate arrays. No refitting, no future-dependent selection."""
from pathlib import Path
import pandas as pd,numpy as np,itertools
from maneuver import order,B,comfort
out=Path(__file__).resolve().parent/'study'
def sweep():
 allrows=[]
 t=pd.read_csv(out/'actions3.csv.gz')
 for split,g in [('main',t[~t.site]),('held',t[t.site]),('extra',pd.concat([pd.read_csv(f) for f in sorted((out/'v3').glob('*.rep.gz'))]))]:
    assert (np.arange(len(g))%20==g.action.to_numpy()).all()
    keep=g.road.to_numpy()[::20]
    i=np.arange(keep.sum())
    w,h,u,y,val,hit,add=[g[k].to_numpy().reshape(-1,20)[keep] for k in 'w h wp hp road hit new'.split()]
    effort=(B/6)**2+np.repeat([0.,.25,.25,1.,1.],4)
    for eps,c,b,cap,eta in itertools.product([.01,.025,.05,.075,.1],[0,.004,.008,.012,.016],[0,.5,1.],[0,.02,.04],[0,.25,1.]):
        f=w+b*(u-w);d=h+b*(y-h)
        v=np.where(val,f,np.inf).min(1)
        gentle=(val&comfort&(f<=eps)).any(1)
        ok=val&(~gentle[:,None]|comfort)&(f<=np.where(v<=eps,eps,v+cap)[:,None])
        k=order[np.where(ok,f+eta*d+c*effort,np.inf)[:,order].argmin(1)]
        k[f[:,0]<=eps]=0
        assert val[i,k].all()
        allrows.append([split,len(i),eps,c,b,cap,eta,(k!=0).sum(),hit[i,k].sum(),add[i,k].sum()])
 df=pd.DataFrame(allrows,columns='group n budget cost mix cap eta changed hits new'.split())
 df.to_csv(out/'new/sweep.csv',index=False)
 z=df.query("budget==.05 & cost==.008 & mix==.5 & cap==.02 & eta==1")
 print(z.to_string(index=False));assert z.hits.tolist()==[104,20,36]
if __name__=='__main__':sweep()

