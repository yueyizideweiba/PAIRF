import solver6 as old
from solver6 import *
from policy9 import choose
engine=ctypes.CDLL(str(Path(__file__).with_name('ego9.so')))
engine.evaluate.argtypes=[ctypes.c_int,buf,buf,buf];engine.evaluate.restype=None
def score(obs,poses):
    x=np.ascontiguousarray(obs,dtype='d')
    p=np.ascontiguousarray(np.stack(poses,2),dtype='d')
    assert x.shape==(len(x),20,4,5) and p.shape==(len(x),20,3,75)
    z=np.zeros((len(x),20,8))
    engine.evaluate(len(x),x,p,z)
    assert np.isfinite(z).all() and z.min()>-1e-7 and z.max()<1.00001
    E,H,G,P,A,Q,extra,_=np.moveaxis(z,2,0)
    cut=(abs(np.cos(obs[:,-1,3,4]))<=.70710678)
    A[cut]=G[cut];Q[cut]=P[cut]
    pred=fields(obs,poses,'mixed')
    F=.7*E+.15*(pred[0]+pred[2])
    D=.7*H+.15*(pred[1]+pred[3])
    return F,D,G,P,A,Q,extra
def control(obs,poses,valid,pol):
    if pol in ['guard','node','guardplain']:return old.control(obs,poses,valid,pol)
    i=np.arange(len(obs));v=score(obs,poses)
    c=.008*((B/6)**2+np.repeat([0.,.25,.25,1.,1.],4))
    k,r=choose(*[q[:,order] for q in v],valid[:,order],np.broadcast_to(comfort[order],valid.shape),np.broadcast_to(c[order],valid.shape),np.zeros(len(i),int),pol)
    k=order[k];r=order[r]
    F,D,G,P,A,Q,extra=v
    return k,np.column_stack((r,r,F[i,r],F[i,k],G[i,r],G[i,k],P[i,r],P[i,k]))
