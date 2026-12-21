"""Time-resolved PAIRF. Geometry is identical to the binary first-contact query.

The two outputs have distinct estimands. H is a within-window hit mass. E is
a time-averaged, bounded proximity score, not a calibrated probability.
"""
import ctypes,hashlib,shutil,subprocess,tempfile
from pathlib import Path
from functools import lru_cache
import torch
import numpy as np
from .path_contact import draws
from .paired_braking import ACTIONS

def weights(steps):
    # 1.5 seconds half-life on a three-second horizon.
    w=np.exp2(-2*np.arange(1,steps+1)/steps)
    return w/w.sum()

def reference(s,grid,n=32):
    """Small independent CPU reference. s follows path_contact.inputs."""
    z=draws(n)
    a,b=z.T
    def at(p):
        x=s[...,0,None]-p[0]+s[...,2,None]*a+s[...,3,None]*b
        y=s[...,1,None]-p[1]+s[...,15,None]*a+s[...,6,None]*b
        sn,cs=s[...,4,None],s[...,5,None]
        q=np.maximum.reduce((abs(x)/s[...,7,None],abs(y)/s[...,8,None],
                    abs(x*cs+y*sn)/s[...,9,None],abs(x*sn-y*cs)/s[...,10,None]))
        e=np.exp2(-q**2).mean(-1)@weights(s.shape[-2])
        h=(q<=1).any(-2).mean(-1)
        return np.stack([(k*s[...,0,11]).sum(2) for k in (h,e)])
    return np.stack([at(p) for p in grid],-1)

@lru_cache(None)
def library():
    src=Path(__file__).with_suffix('.cu')
    cc=''.join(map(str,torch.cuda.get_device_capability()))
    dest=Path.home()/'.cache'/'qtp_contact'
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/f'exposure_{cc}_{hashlib.sha256(src.read_bytes()).hexdigest()[:16]}.so'
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            a=Path(tmp)/'field.so'
            subprocess.run(['nvcc','-arch=sm_'+cc,'-O3','-shared','-Xcompiler','-fPIC',str(src),'-o',str(a)],check=True)
            a.replace(path)
    func=ctypes.CDLL(str(path)).compute
    func.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*4+[ctypes.c_void_p]
    return func

def query(s,grid=((0.,0.),),n=32,*,cpu=False):
    """Return [2, pair, action, grid]. Input uses ego axes, metres."""
    s=np.asarray(s);g=np.asarray(grid)
    if (s.ndim!=5 or s.shape[-1]!=16 or g.shape!=(len(g),2) or not len(g)
        or not all(s.shape) or not np.isfinite(s).all() or not np.isfinite(g).all()
        or (s[...,7:11]<=0).any() or s.size>=2**31 or n not in (32,64,128,256,512,1024)):
        raise ValueError("Invalid input to PAIRF")
    if cpu or not torch.cuda.is_available() or not shutil.which('nvcc'):
        return reference(s,g,n)
    b,a,k,t,_=s.shape;m=len(g)
    if b*a*k*m>=2**26:raise ValueError("Split grid into smaller batches")
    def upload(x):return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32,device='cuda')
    state,pos,w=map(upload,(s,g,weights(t)))
    out=torch.empty((b,a,k,m,2),device='cuda')
    y=0
    for z in np.split(draws(n),n//32):
        c=upload(z)
        rc=library()(state.data_ptr(),c.data_ptr(),pos.data_ptr(),w.data_ptr(),out.data_ptr(),
                     m,t,32,b*a*k*m,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        y=y+out.sum(2)
    return (y*(32/n)).movedim(-1,0).cpu().numpy().clip(0,1)

def rollout(velocity,accel,queue,dt=.02,jerk=20.):
    """Constant target after the pending segment. Output positions at 25 Hz."""
    v=np.asarray(velocity,dtype=float);a=np.asarray(accel,dtype=float);q=np.asarray(queue,dtype=float)
    if q.ndim!=2 or q.shape[0]!=len(v) or a.shape!=v.shape or dt!=.02 or q.shape[1]>=150:
        raise ValueError('Expected a 50 Hz pending command history')
    N=len(v)
    x=np.zeros((N,4));v=np.broadcast_to(v[:,None],x.shape);a=a[:,None]
    path=[]
    for t in range(150):
        cmd=q[:,t:t+1] if t<q.shape[1] else -ACTIONS
        a=a+np.clip(cmd-a,-jerk*dt,jerk*dt)
        u=np.maximum(0,v+a*dt)
        x=x+.5*dt*(v+u)
        v=u
        if t%2:path.append(x)
    return np.stack(path,-1)

def select(front,rear,h,e,mode='full'):
    """Choose an action on the same feasible set as the longitudinal gap guard.
    h,e [sample, action, neighboring vehicle]. Reference is the gap-only choice.
    """
    gap=np.minimum(front,rear)
    if gap.ndim!=2 or gap.shape[1]!=4:raise ValueError('Expected four action margins')
    valid=gap>=1.
    ref=np.where(valid.any(1),valid.argmax(1),gap.argmax(1))
    if mode=='gap':return ref
    if h.shape!=e.shape or h.shape[:2]!=gap.shape or h.ndim!=3 or h.shape[2]==0:
        raise ValueError('Expected matching action-wise contact and exposure scores')
    if not (np.isfinite(h).all() and np.isfinite(e).all()):raise ValueError('Nonfinite scores')
    H=1-(1-h).prod(2)
    E=e.max(2)
    change=(e-e[np.arange(len(e)),ref,None,:]).max(2).clip(min=0.)
    cost={'hard':H,'soft':E+change,'full':H+E+change,'unpaired':H+E}[mode]
    J=cost+.02*(ACTIONS/6.)**2
    return np.where(valid.any(1),np.where(valid,J,np.inf).argmin(1),ref)
