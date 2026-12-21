import traffic6 as l
import numpy as np
from analysis5 import get,root
def snapshots(label,kind,seed,picks=None):
 a=get(label,kind,'node');b=get(label,kind,'guard')
 ii=a.RC&~b.hit
 if picks is None:picks=a[ii].case.to_list()
 data=l.sample(kind,1024,seed).iloc[picks]
 vs=[]
 for p,ref in zip(['node','guard'],[a,b]):
    x,log=l.simulate(kind,data,p,18,True)
    gaps=l.contacts(x.reshape(-1,4,5)).reshape(len(x),126,-1)
    stop=np.where((gaps<=0).any(-1),np.arange(126),125).min(1)
    np.testing.assert_array_equal(stop,ref.stop.values[picks])
    vs.append((x,log,gaps))
 for k,i in enumerate(picks):
    t=min(a.stop[i],b.stop[i]);z=[]
    for x,log,g in vs:
        cmd=log[log[:,0]==k]
        z.append((x[k],cmd,g[k]))
    print(kind,i,t,'rc',np.round([u[2][:t+1,5].min() for u in z],2),'positions',np.round([u[0][t,[0,2,3],:2].ravel() for u in z],1).tolist(),'init',np.round(x[k,0,[2,3],:2].ravel(),1),'act',[u[1][:5,2].tolist() for u in z],flush=True)
    np.savez(root/f'snapshot5_{kind}_{i}.npz',states=np.array([u[0] for u in z]),actions0=z[0][1],actions1=z[1][1],gaps=np.array([u[2] for u in z]),stop=t)
if __name__=='__main__':
 snapshots('blind','signal',1021732)
 snapshots('primary','resume',978013)
