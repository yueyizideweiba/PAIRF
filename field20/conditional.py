"""Response branches for the follower. Same delay and driver model across candidate maneuvers.
Simulation remains in loop.py; it never supplies true driver parameters to the predictor.
"""
import loop as sim
from loop import np,torch,dev,Path,sys,out,pd,L,W
default=sim.fields
def projected_rear(st,pose):
    # Vectorized candidate paths. Approximate response to entry into a 2 s headway.
    X,Y,theta=pose
    x=X+st[:,0,None,None,0];y=Y+st[:,0,None,None,1]
    vx=st[:,2,2,None,None]
    t=sim.T
    rear=st[:,2,0,None,None]+vx*t
    v0=np.diff(x,axis=-1,prepend=np.broadcast_to(st[:,0,0,None,None],x[:,:,:1].shape))/.04
    diff=x-rear-L
    related=abs(y)<W
    onset=related&(diff<2+1.5*vx+vx*np.maximum(vx-v0,0)/8)
    # Two response latencies and a non-responding branch. Braking to stop without reversing.
    first=np.where(onset.any(-1),onset.argmax(-1)*.04,4.)
    tau=np.maximum(0,t-first[:,:,None,None]-np.array([.4,1.2])[None,:,None])
    tau=np.minimum(tau,vx[...,None]/5)
    elapsed=np.minimum(t,tau+first[:,:,None,None]+np.array([.4,1.2])[None,:,None])
    xrear=st[:,2,0,None,None,None]+vx[...,None]*elapsed-2.5*tau**2
    co,s=np.abs(np.cos(theta)),np.abs(np.sin(theta))
    u=(1+co)*L/2+s*W/2
    v=(1+co)*W/2+s*L/2
    dx=x[:,:,None]-xrear
    dy=y[:,:,None]
    a=theta[:,:,None]
    long=np.maximum(abs(dx),abs(dx*np.cos(a)+dy*np.sin(a)))-u[:,:,None]
    lat=np.maximum(abs(dy),abs(-dx*np.sin(a)+dy*np.cos(a)))-v[:,:,None]
    return np.maximum(long,lat).min(-1)
@torch.inference_mode()
def evalfield(obs,poses,cross,mode):
    if mode!='mixed':return default(obs,poses,cross,mode)
    st=obs[:,-1]
    g,p=sim.trajectory(obs,cross,mode)
    vv=np.diff(g,axis=3,prepend=np.broadcast_to(st[:,1:,None,None,:2],g[:,:,:,:1].shape))
    angle=np.where(np.linalg.norm(vv,axis=-1)>.01,np.arctan2(vv[...,1],vv[...,0]),np.pi/2-st[:,1:,None,None,4])
    def tensor(x):return torch.as_tensor(x,device=dev,dtype=torch.float32)
    ang=tensor(angle[:,None]);a=tensor(poses[2][:,:,None,None])
    c,s=(a-ang).cos().abs(),(a-ang).sin().abs()
    u=(1+c)*(.5*L)+s*(.5*W);v=(1+c)*(.5*W)+s*(.5*L)
    dx=tensor(g[:,None,...,0])-tensor((poses[0]+st[:,0,None,None,0])[:,:,None,None])
    dy=tensor(g[:,None,...,1])-tensor((poses[1]+st[:,0,None,None,1])[:,:,None,None])
    def sep(h):
        C,D=h.cos(),h.sin()
        return torch.maximum((dx*C+dy*D).abs()-u,(dx*D-dy*C).abs()-v)
    gap=torch.maximum(sep(a),sep(ang)).amin(-1)
    resp=tensor(projected_rear(st,poses))
    pr=tensor(p[:,None]);vals=[]
    for delta in [0.,.30]:
        event=gap<=delta
        r=(pr*event).sum(-1);h=(pr*(event&~event[:,:1])).sum(-1)
        ev=resp<=delta
        r[:,:,1]=.1*r[:,:,1]+.45*ev.float().sum(-1)
        h[:,:,1]=.1*h[:,:,1]+.45*(ev&~ev[:,:1]).float().sum(-1)
        vals.extend([1-(1-r).prod(-1),h.amax(-1)])
    return torch.stack(vals).cpu().numpy().clip(0,1)
def activate():
    sim.fields=evalfield
    sim.root=out/'conditional'
    sim.root.mkdir(exist_ok=True)
if __name__=='__main__':
    activate()
    for seed in (71357,65213):
        sim.run(seed,512,18,['pair','nopair','brake','legacy','hard'])
