"""Secondary CARLA selector adding interacting cross-traffic to the forecasts."""
import numpy as np
import simulate
from opportunities import rollout
from planner import brake_plan,separation
from itertools import combinations
from layout import axis
def choose(obs,refs,mode,van):
    base,info=brake_plan(obs,refs,mode[:3]+'ego',van)
    policy=mode[3:]
    indices=np.flatnonzero(info['eligible'])
    n=len(info['eligible'])
    b=np.r_[0.,np.tile(np.arange(1.,4.1,.5),(n-1)//7)]
    tau=np.r_[0.,np.repeat(np.arange(3)*.30,7)][:n]
    p,v,xy,ped=obs
    if ped is not None:raise ValueError('Route model restricted to car junctions')
    if v[0]<=.2 or len(np.unique(b[indices]*(tau[indices]==0.)))<=1:
        return base,info
    queries=np.unique(np.r_[indices,0])
    tube=rollout(refs,p,v,b[queries],tau[queries])
    ok=np.isin(queries,indices)
    r=np.flatnonzero(queries==info["r"])[0]
    pairs=list(combinations(range(len(v)),2))
    D=np.stack([separation(tube[:,:,:,i],tube[:,:,:,j]) for i,j in pairs],-1)
    score=.5*(D<=0.)+.5*np.clip(1-D/1.25,0,1)
    ego=score[:,:,:,:len(v)-1].max((0,3))
    ok&=~((ego>=1.)&(ego[:,[r]]<1.)).any(0)
    ok&=(ego.mean(0)<=ego[:,r].mean()+1e-10)
    z=score[:,:,:,len(v)-1:]
    changing=(np.ptp(z[:,:,ok],axis=2,keepdims=True)>1e-9)
    z=z*changing
    k0=np.flatnonzero(queries==0)[0]
    C=np.minimum(z,z[:,:,[k0]]).max((0,3)).mean(0)
    P=np.maximum(z-z[:,:,[k0]],0).max((0,3)).mean(0)
    G=z.max((0,3)).mean(0)
    gaps=np.arange(1,20)[:,None]*.15-tau
    effective=np.clip(gaps,0.,v[0]/np.maximum(b,.001))
    loss=.5*b*effective[-1]**2+v[0]*np.maximum(gaps[-1]-effective[-1],0)
    fee=.008*loss+.0001*b**2
    J=(np.array(info['risk'])+fee)[queries]+dict(ego=0.,full=C+P,noP=C,direct=G)[policy]
    j=int(np.where(ok,J,np.inf).argmin()) if policy!='ego' and changing.any() else r
    k=int(queries[j]);info.update(k=k,look=queries.tolist(),look_ok=ok.tolist(),lookC=C.tolist(),lookP=P.tolist(),lookD=G.tolist(),look_active=int(changing.sum()))
    return float(b[k]*(tau[k]==0.)),info
if __name__=='__main__':
    simulate.brake_plan=choose
    simulate.main()
