"""Independent NumPy implementation of the two paired decision operators.

The caller supplies only trajectories or pair scores computed from observations.
This module never handles a simulator, dataset or policy name.
"""
from dataclasses import dataclass
import numpy as np

def peaks(score, anchor):
    """Maximum over a common nonempty support (..., coordinate).
    Coordinates here may include driver response, vehicle pair and time.
    """
    s,h=np.broadcast_arrays(np.asarray(score,float),np.asarray(anchor,float))
    if not s.ndim or not s.shape[-1] or not (np.isfinite(s).all() and np.isfinite(h).all()):
        raise ValueError('need a finite non-empty shared support')
    common=np.minimum(s,h)
    return common.max(-1),(s-common).max(-1),s.max(-1)

@dataclass(frozen=True)
class Result:
    action: int
    worst_increase: np.ndarray
    mean_risk: np.ndarray
    allowed: np.ndarray

def select(pair_risk, weight, feasible, reference, ego_cost, order=None,
           *, per_response=True, tol=1.e-9):
    """One decision. pair_risk[driver, action, pair] contains predicted
    worst scores over time. Supply only non-ego pairs. Feasibility already
    includes the original ego constraints. reference is the nominal ego action.
    This is the mean-risk objective with either strict or mean increment gate.
    """
    x=np.asarray(pair_risk,float); w=np.asarray(weight,float)
    ok=np.array(feasible,bool,copy=True); c=np.asarray(ego_cost,float)
    if x.ndim!=3 or min(x.shape)<1 or w.shape!=(x.shape[0],) or ok.shape!=(x.shape[1],) or c.shape!=ok.shape:
        raise ValueError('incompatible shapes')
    if not (np.isfinite(c).all() and (w>=0).all() and np.isclose(w.sum(),1) and ((x>=0)&(x<=1)).all()):
        raise ValueError('invalid costs, weights or pair risks')
    a=np.arange(len(c))
    priority=a if order is None else np.asarray(order)
    if not np.issubdtype(priority.dtype,np.integer) or not np.array_equal(np.sort(priority),a):
        raise ValueError('order must be a permutation')
    if not isinstance(reference,(int,np.integer)) or not 0<=reference<len(c) or not ok[reference]:
        raise ValueError('reference must be feasible')
    active=np.ptp(x[:,ok,:],axis=1,keepdims=True)>tol
    score=np.sum(w[:,None]*(active*x).max(axis=-1),axis=0)
    regret=np.maximum(x-x[:,[reference],:],0.).max(axis=(0,2))
    ok &= (regret<=tol) if per_response else (score<=score[reference]+tol)
    k=int(priority[np.argmin(np.where(ok,score+c,np.inf)[priority])])
    if score[k]>=score[reference]-tol:
        k=reference
    return Result(k,regret,score,ok)
