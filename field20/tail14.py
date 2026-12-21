import solver6 as old
from solver6 import *
from policy9 import choose
engine=ctypes.CDLL(str(Path(__file__).with_name('engine14t.so')))
engine.evaluate.argtypes=[ctypes.c_int,buf,buf,buf,buf];engine.evaluate.restype=None
def score(obs,poses):
    x=np.ascontiguousarray(obs,dtype='d')
    p=np.ascontiguousarray(np.stack(poses,2),dtype='d')
    assert x.shape==(len(x),20,4,5) and p.shape==(len(x),20,3,75)
    z=np.zeros((len(x),20,8))
    edge=np.zeros((len(x),16,20,13));engine.evaluate(len(x),x,p,z,edge)
    assert np.isfinite(z).all() and z.min()>-1e-7 and z.max()<1.00001
    E,H,G,P,A,Q,extra,_=np.moveaxis(z,2,0)
    cut=(abs(np.cos(obs[:,-1,3,4]))<=.70710678)
    A[cut]=G[cut];Q[cut]=P[cut]
    pred=fields(obs,poses,'mixed')
    E=(edge[:,:,:,1:4].max(-1)*edge[:,:,:,0]).sum(1)
    F=.7*E+.15*(pred[0]+pred[2])
    D=.7*H+.15*(pred[1]+pred[3])
    return F,edge
def control(obs,poses,valid,pol):
    if pol in ['guard','node','guardplain']:return old.control(obs,poses,valid,pol)
    if pol in ("protect","mean","solo"):
        import model10
        return model10.control(obs,poses,valid,pol)
    i=np.arange(len(obs));F,edge=score(obs,poses)
    c=.008*((B/6)**2+np.repeat([0.,.25,.25,1.,1.],4))
    from choice14 import select
    k,r,U,V,L=select(F[:,order],valid[:,order],np.broadcast_to(comfort[order],valid.shape),np.broadcast_to(c[order],valid.shape),np.zeros(len(i),int),edge[:,:,order,1:7],edge[:,:,0,0],pol,proximity=edge[:,:,order,7:],lam=.25 if pol=="late25" else 1.)
    return order[k],np.column_stack((order[r],order[r],F[i,order[r]],F[i,order[k]],U[i,r],U[i,k],V[i,k],L[i,k]))
