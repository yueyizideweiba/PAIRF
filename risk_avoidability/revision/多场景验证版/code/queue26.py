"""Ablate history in the *response*, keeping the base ego planner fixed.
Only the observed pre-decision prefix reaches the projected response queue.
"""
import ctypes
from pathlib import Path
import sys
import numpy as np
import study25 as s
from experiments.solver.pairf_history import follower_evidence
ROOT=Path(__file__).resolve().parent
lib=ctypes.CDLL(str(ROOT/'queue26.so'))
double=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.paired.argtypes=[ctypes.c_int,ctypes.c_int,double,double,double,double]
lib.paired.restype=None
def queue(prefix,poses,lag):
    assert prefix.shape[1]>=41 and prefix.shape[1]%2==1 and prefix.shape[2:]==(4,5)
    assert ((0<=lag)&(lag<=31)).all()
    n=len(prefix)
    z=np.zeros((n,30,29,7))
    lib.paired(n,prefix.shape[1]-41,np.ascontiguousarray(prefix,'d'),
               np.ascontiguousarray(np.stack(poses,2),'d'),np.ascontiguousarray(lag,'d'),z)
    w=z[:,:,0,0]
    assert np.isfinite(z).all() and (w.sum(1)>0).all()
    return z[:,:,:28,1:],z[:,:,28:,1:],w/w.sum(1,keepdims=True)

def control_factory(warm,mem):
    assert warm
    def control(obs,poses,valid,pol,prefix):
        assert prefix.shape[1]>=41
        keys=[s.sha256(b''.join(p[i].tobytes() for p in [obs,prefix,valid,*poses])).digest() for i in range(len(obs))]
        j=np.array([i for i,k in enumerate(keys) if k not in mem],int)
        if len(j):
            ps=tuple(t[j] for t in poses)
            hist=prefix[j]
            data=s.a.world(obs[j],ps,valid[j],hist[:,40:])
            for ii,i in enumerate(j):
                mem[keys[i]]=tuple(t[ii] for t in data)
        F,e,h,w=(np.stack(o) for o in zip(*(mem[k] for k in keys)))
        F=F.clip(0,1)
        evidence=follower_evidence(prefix)
        mode=pol.removeprefix('renew17')
        if mode in ['ref','adapt']:
            return s.policy(F,e,h,w,valid,evidence.accepted,mode)
        # The nominal ego decision r is unchanged. Add the history-based branchwise
        # protection to the old mask, then recompute pair sensitivity only on that set.
        args=(s.mild,s.cost,np.arange(28)>=4)
        old=s.reselect(F,e,h,w,valid,*args,priority=s.idx,evidence=evidence.accepted)
        chosen=old.ego.copy()
        ids=np.flatnonzero(old.eligible.sum(1)>1)
        if len(ids):
            u,v,y=queue(prefix[ids],tuple(t[ids] for t in poses),evidence.lag_ticks[ids])
            r=old.ego[ids]
            a=u[np.arange(len(ids)),:,r,:3][:,:,None,:]
            own=u[:,:,:,:3]
            bad=(((own==1)&(a<1))|((own>.4)&(a<=.4))).any((1,3))
            ok=old.eligible[ids]&~bad
            assert ok[np.arange(len(ids)),r].all()
            bg=u[:,:,:,3:]
            act=(np.where(ok[:,None,:,None],bg,-np.inf).max(2)-np.where(ok[:,None,:,None],bg,np.inf).min(2)>1e-9)[:,:,None,:]
            from experiments.solver.pairf_reselection import upper_quarter
            N=(y[:,:,None]*(np.minimum(bg,v[:,:,:,3:])*act).max(-1)).sum(1)
            P=upper_quarter((np.maximum(0,bg-v[:,:,:,3:])*act).max(-1),y)
            D=(bg*act).max(-1)
            score={'queue':N+P,'drop':N,'direct':(D*y[:,:,None]).sum(1),'worst':upper_quarter(D,y)}[mode]
            merit=np.where(ok,F[ids]+s.cost+score,np.inf)
            k=s.idx[merit[:,s.idx].argmin(1)]
            chosen[ids]=np.where(act.any((1,2,3)),k,r)
        i=np.arange(len(chosen));r=old.ego
        assert old.eligible[i,chosen].all()
        return chosen,np.column_stack((r,r,F[i,r],F[i,chosen],np.zeros((len(i),4))))
    return control
s.closure=control_factory
s.prev.compatible=lambda x:follower_evidence(x).accepted
if __name__=='__main__':
    tag,part,parts=sys.argv[1:4]
    for j,k in enumerate(s.BASE+s.SHIFT+s.NEW):
        if j%int(parts)==int(part):
            s.run(tag,k,15237263+913*j,576,True,'hold ref adapt queue drop direct worst'.split())
