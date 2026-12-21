"""Closed-loop selectors. No access to scenario labels, driver instructions or latent response time."""
from assist4 import *
import ctypes
from pathlib import Path
import updated as up
from forecast5 import model
from functools import lru_cache
lib=ctypes.CDLL(str(Path(__file__).with_name('long5.so')))
buf=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.evaluate.argtypes=[ctypes.c_int,buf,buf,buf];lib.evaluate.restype=None
orig=up.get_net
@lru_cache(1)
def wide(mode):
    assert mode=='map'
    n=model('wide')
    n.load_state_dict(torch.load(out/'network5/wide.pt',map_location='cpu',weights_only=True))
    return n.eval().to(dev)
def interactions(obs,poses):
    x=np.ascontiguousarray(obs,dtype='d')
    p=np.ascontiguousarray(np.stack(poses,2),dtype='d')
    assert x.shape==(len(x),20,4,5) and p.shape==(len(x),20,3,75)
    z=np.zeros((len(x),20,7));lib.evaluate(len(x),x,p,z)
    assert np.isfinite(z).all() and z.min()>-1e-6 and z.max()<1.000001
    return np.moveaxis(z,2,0)
def control(obs,poses,valid,pol):
    up.get_net=wide if 'wide' in pol else orig
    z=fields(obs,poses,'mixed')
    base=sim.select(z[:4],valid,'pair')
    if pol in ['pair','wide','brake']:
        if pol=='brake':base=sim.select(z[:4],valid,'brake')
        return base,np.column_stack([base,base,np.zeros((len(base),6))])
    cross=(abs(np.cos(obs[:,-1,3,4]))>.70710678)[:,None]
    E,H,G,P,tot,inc,rc=interactions(obs,poses)
    w,h=.5*(z[0]+z[2]),.5*(z[1]+z[3])
    alpha=.7 if 'mix' not in pol else .4
    F=alpha*E+(1-alpha)*w
    D=alpha*H+(1-alpha)*h
    if 'plain' in pol: D*=0;P*=0
    effort=(B/6)**2+np.repeat([0.,.25,.25,1.,1.],4)
    def choose(R,cost):
        least=np.where(valid,R,np.inf).min(1)
        day=(valid&comfort&(R<=.05)).any(1)
        ok=valid&(~day[:,None]|comfort)&(R<=np.where(least<=.05,.05,least+.02)[:,None])
        sel=order[np.where(ok,cost+.008*effort,np.inf)[:,order].argmin(1)]
        return np.where(R[:,0]<=.05,0,sel)
    direct=choose(F,F+D)
    kappa=2 if 'strict' in pol else .85
    if 'node' in pol:k=direct
    elif 'guard' in pol:
        # Maintain the direct tier, bound direct regret. Do not intervene for a constant background risk.
        i=np.arange(len(F))
        cap=F[i,direct,None]
        allowed=valid&(F<=np.where(cap<=.05,np.minimum(.05,cap+.02),cap+.02))
        day=(valid&comfort&(F<=.05)).any(1)
        allowed &= (~day[:,None]|comfort)
        if 'raw' in pol: S=G
        elif 'inc' in pol:S=P
        else:S=G+P
        value=F+D+S+.008*effort
        best=order[np.where(allowed,value,np.inf)[:,order].argmin(1)]
        switch=(value[i,best]+.02<value[i,direct])&(S[i,best]+.02<S[i,direct])
        k=np.where(switch,best,direct)
        assert allowed[i,k].all()
    elif 'sum' in pol:
        # Add the secondary event even when ego risk is large. Penalize new conflicts.
        cost=F+G if "noinc" in pol else F+G+P
        k=choose(cost,cost if "unpaired" in pol else cost+D)
    elif 'yield' in pol:
        measure=F+G+P
        k=choose(measure,measure+D)
        # If an adjacent traffic stream is exposed, prefer to keep the ego in front of its follower.
        unsafe=(G.max(axis=1)>.03)[:,None]&cross
        restrained=valid&(~unsafe|(np.arange(20)<12))
        if 'stop' in pol:restrained=valid&(~unsafe|(np.arange(20)<4))
        k=choose(measure,measure+D+np.where(restrained,0,.35))
        if 'force' in pol:
            R=measure.copy();R[~restrained]=5
            k=choose(R,R+D)

    else:
        A=F+(tot-E)*alpha
        if 'noinc' in pol:k=choose(A,A+D)
        elif 'all' in pol:k=choose(A+kappa*P,A+D+kappa*P)
        elif 'edge' in pol:k=choose(F+kappa*P,F+D+kappa*P)
        else:k=choose(A,A+D+kappa*P)
    i=np.arange(len(k))
    return k,np.column_stack([base,direct,F[i,direct],F[i,k],G[i,direct],G[i,k],P[i,direct],P[i,k]])
