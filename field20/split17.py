from model14r import *
import model14r
extra=ctypes.CDLL(str(Path(__file__).with_name('roll15.so')))
extra.paired.argtypes=[ctypes.c_int,ctypes.c_int,buf,buf,buf];extra.paired.restype=None
from choice15c import choose15,positive
def predict17(obs,poses,valid,pol,prefix):
    if pol in ['tier','nop','solo14']:return model14r.control(obs,poses,valid,pol)
    n=len(obs);i=np.arange(n);F,edge=score(obs,poses) if "renew" not in pol or abs(np.cos(obs[0,-1,3,4]))<=.70710678 else (None,np.full((n,1,20,7),1.))
    w=edge[:,:,0,0];N=(w[:,:,None]*edge[:,:,:,4:].max(-1)).sum(1)
    P=(w[:,:,None]*(edge[:,:,:,1:]-edge[:,:,:1,1:]).max(-1).clip(min=0)).sum(1)
    assert np.allclose(w.sum(1),1)
    if abs(np.cos(obs[0,-1,3,4]))>.70710678:
        x=np.ascontiguousarray(prefix,dtype='d')
        z=np.zeros((n,30,21,7))
        extra.paired(n,x.shape[1]-1,x,np.ascontiguousarray(np.stack(poses,2),'d'),z)
        w=z[:,:,0,0].copy()
        if 'flat' in pol:w=np.tile(np.repeat([.7,.3],15),(n,1))
        w/=w.sum(1,keepdims=True)
        assert np.isfinite(w).all()
        e=z[:,:,:20,1:]
        a=z[:,:,20:,1:] if 'reset' not in pol else e[:,:,:1,:]
        if 'renew' in pol:
            pred=fields(obs,poses,'mixed')
            F=.7*(w[:,:,None]*e[:,:,:,:3].max(3)).sum(1)+.15*(pred[0]+pred[2])
            N=(w[:,:,None]*e[:,:,:,3:].max(3)).sum(1)
        pass
    else:
        e=edge[:,:,:,1:];a=e[:,:,:1]
    return F,e,a,w
def decide17(F,e,a,w,valid,pol):
    n=len(F);i=np.arange(n)
    c=.008*((B/6)**2+np.repeat([0.,.25,.25,1.,1.],4))
    from guard17 import rank
    k,r,N,P=rank(F[:,order],valid[:,order],comfort[None,order],c[None,order],np.zeros(n,int),e[:,:,order,:],a,w,pol)
    N=N[:,np.argsort(order)];P=P[:,np.argsort(order)]
    k,r=order[k],order[r]
    return k,np.column_stack((r,r,F[i,r],F[i,k],N[i,r],N[i,k],P[i,k],P[i,r]))

