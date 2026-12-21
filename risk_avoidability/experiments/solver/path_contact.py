"""Joint-path Gaussian quadrature over exact OBB contact, in a fixed ego frame."""
from pathlib import Path
import numpy as np
import shutil, hashlib, tempfile, os
T=np.arange(1,16)*.2
# The sampling helpers below require SciPy, but the shared-input deterministic
# quadrature path (`inputs`) used by the GLR-C baseline does not.  Keep the
# import lazy so the baseline can run in environments without SciPy.
from functools import lru_cache
import ctypes,subprocess,torch
from experiments.solver.paired_braking import longitudinal
@lru_cache(None)
def draws(n):
    from scipy.special import ndtri
    from scipy.stats import qmc
    if n not in (32,64,128,256,512,1024):raise ValueError(n)
    return ndtri(qmc.Sobol(2,scramble=True,seed=37).random_base2(int(np.log2(n))))
@lru_cache(None)
def library():
    src=Path(__file__).with_suffix('.cu')
    capability=''.join(map(str,torch.cuda.get_device_capability()))
    cache=Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'qtp_contact'
    cache.mkdir(exist_ok=True,parents=True)
    signature=hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    lib=cache/f'hit_{capability}_{signature}.so'
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output=Path(tmp)/'hit.so'
            subprocess.run(['nvcc','-arch=sm_'+capability,'-O3','-shared','-Xcompiler','-fPIC',str(src),'-o',str(output)],check=True)
            output.replace(lib)
    func=ctypes.CDLL(str(lib)).compute
    func.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*6+[ctypes.c_void_p]*3
    return func

def quadrature(s,grid,n=256,rotate=False,*,transitions=False):
    """With transitions also return P(hit this action and never hit action zero), on matched draws."""
    from scipy.stats import qmc
    from scipy.special import ndtri
    # s shape [pair,action,mode,step,16] in ego coordinates.
    if s.ndim!=5 or s.shape[4]!=16 or np.shape(grid)!=(len(grid),2):
        raise ValueError("Expected a state tensor with 16 channels and (x,z) origins")
    B,N,K,T,_=s.shape;G=len(grid)
    if not min(B,N,K,T,G) or B*N*K*G>=2**26 or s.size>=2**31:
        raise ValueError("Empty or oversized batch, split the grid")
    points=np.broadcast_to(draws(n),(T,n,2)).copy()
    if rotate:
        a,b=np.split(ndtri(qmc.Sobol(4,scramble=True,seed=37).random_base2(int(np.log2(n)))),2,axis=-1)
        angle=np.arange(1,T+1)[:,None,None]*np.pi/(2*T)
        points=a*np.cos(angle)+b*np.sin(angle)
    assert np.linalg.norm(points,axis=-1).max()<6
    if not torch.cuda.is_available() or not shutil.which("nvcc"):
        if rotate:raise RuntimeError("Temporal sensitivity requires CUDA")
        if transitions:
            return tuple(np.stack(z,-1) for z in zip(*(ref(s,g,n,transitions=True) for g in grid)))
        return np.stack([ref(s,g,n,False)[1][...,-1] for g in grid],-1)
    p,inp,g=[torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32) for x in (points,s,grid)]
    out=torch.empty((B,N,K,G),device='cuda',dtype=torch.float32)
    added=torch.empty_like(out) if transitions else None
    rc=library()(p.data_ptr(),inp.data_ptr(),g.data_ptr(),n,T,B,G,N,K,out.data_ptr(),added.data_ptr() if transitions else None,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(rc)
    result=out.sum(2).cpu().numpy()
    return (result,added.sum(2).cpu().numpy()) if transitions else result
def ref(s,g=(0.,0.),n=256,rectangle=False,*,transitions=False):
    # Independent vectorized float64 implementation including time curves.
    a,b=draws(n).T
    x=s[...,0,None]-g[0]+a*s[...,2,None]+b*s[...,3,None]
    y=s[...,1,None]-g[1]+a*s[...,15,None]+b*s[...,6,None]
    hit=(abs(x)<=s[...,7,None]) & (abs(y)<=s[...,8,None])
    if not rectangle:
        hit&=(abs(x*s[...,5,None]+y*s[...,4,None])<=s[...,9,None])&(abs(x*s[...,4,None]-y*s[...,5,None])<=s[...,10,None])
    if transitions:
        event=hit.any(axis=-2)
        return tuple((v.mean(-1)*s[...,0,11]).sum(2) for v in (event,event&~event[:,:1]))
    return tuple((v.mean(-1)*s[...,11]).sum(2) for v in [hit,np.maximum.accumulate(hit,axis=-2)])

def inputs(es,os,preds,steps=75,static=False,stable=True):
    xy,cv,p=map(np.stack,zip(*preds))
    if not (len(es)==len(os)==len(preds) and xy.shape==(len(es),8,15,2)
            and cv.shape==(len(es),8,15,3) and p.shape==(len(es),9)
            and np.isfinite(xy).all() and np.isfinite(cv).all() and np.isfinite(p).all()
            and np.min(p)>=0 and np.allclose(p.sum(1),1,atol=2.e-5)):
        raise ValueError("Expected eight 3-second QTP modes with finite scales and normalized weights")
    y=np.array([o.position for o in os])
    vel=np.array([o.velocity for o in os])
    oyaw=np.array([o.yaw for o in os])
    xy=np.concatenate((xy,(y[:,None]+vel[:,None]*T[None,:,None])[:,None]),1)
    xy=np.concatenate((np.broadcast_to(y[:,None,None],(len(es),9,1,2)),xy),2)
    cv=np.concatenate((cv,np.broadcast_to(T[:,None]**4*np.array([1.,0,1]),(len(es),1,15,3))),1)
    # PSD square root is invariant to arbitrary flips of the eigenbasis.
    sig=np.stack((cv[...,0],cv[...,1],cv[...,1],cv[...,2]),-1).reshape(*cv.shape[:-1],2,2)
    val,U=np.linalg.eigh(sig)
    L=(U*np.sqrt(np.maximum(val,1e-8))[...,None,:])@U.swapaxes(-2,-1)
    L=np.pad(L,((0,0),(0,0),(1,0),(0,0),(0,0)))
    diff=np.diff(xy,axis=2)
    yaw=np.arctan2(diff[...,0],diff[...,1])
    yaw[:,:,0]=oyaw[:,None]
    for j in range(1,15):
        yaw[:,:,j]=np.where(np.linalg.norm(diff[:,:,j],axis=-1)>(.1 if stable else 1e-6),yaw[:,:,j],yaw[:,:,j-1])
    assert steps%15==0
    hz=steps//15
    idx=np.arange(steps)//hz
    alpha=((np.arange(steps)%hz+1)/hz)[None,None,:,None]
    xy=xy[:,:,idx]*(1-alpha)+xy[:,:,idx+1]*alpha
    L=L[:,:,idx]*(1-alpha[...,None])+L[:,:,idx+1]*alpha[...,None]
    yaw=yaw[:,:,idx]
    v=np.array([e.velocity for e in es])
    speed=np.linalg.norm(v,axis=1)
    eyaw=np.where(speed>1e-6,np.arctan2(*v.T),[e.yaw for e in es])
    cs,sn=np.cos(eyaw),np.sin(eyaw)
    R=np.stack([sn,cs,cs,-sn],1).reshape(len(es),2,2)
    b=np.arange(1,steps+1)*3/steps
    disp=longitudinal(speed,b).reshape(len(es),8,steps)[:,[0,1,2,3,5,6,7]]
    if static:disp=np.concatenate([disp,disp[:,:1]*0],1)
    pos=(xy-np.array([e.position for e in es])[:,None,None])@R[:,None]
    sig=R[:,None,None]@L@R[:,None,None]
    co=np.cos(yaw-eyaw[:,None,None]);si=np.sin(yaw-eyaw[:,None,None])
    ow,_,ol=np.array([o.dimensions for o in os]).T[:,:,None,None]/2
    ew,_,el=np.array([e.dimensions for e in es]).T[:,:,None,None]/2
    C,D=abs(co),abs(si)
    parts=[sig[...,0,0],sig[...,0,1],si,co,sig[...,1,1],
           el+C*ol+D*ow,ew+D*ol+C*ow,ol+C*el+D*ew,ow+D*el+C*ew,p[...,None]]
    data=np.empty((len(es),disp.shape[1],9,steps,16),dtype='f')
    data[...,0]=pos[:,None,:,:,0]-disp[:,:,None]
    data[...,1]=pos[:,None,:,:,1]
    for i,a in enumerate(parts):data[...,2+i]=a[:,None]
    # Bound every Sobol draw conservatively. Only used for broad-phase rejection.
    radius=np.linalg.norm(sig,axis=(-2,-1))*6
    data[...,12:]=data[...,7:11]+radius[:,None,:,:,None]+1e-4
    data[...,15]=data[...,3]
    return data,R

def expand(q):
    return np.take(q,[0,1,2,3,0,4,5,6],axis=1).reshape(len(q),2,4,*q.shape[2:])

def batch(es,os,preds,n=256):
    s,_=inputs(es,os,preds)
    q=quadrature(s,np.zeros((1,2)),n)[:,:,0]
    return expand(q).clip(0,1)
