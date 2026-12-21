"""Inference-only PAIRF interface with the strict high-residual-risk fallback."""
import numpy as np
from guard17 import rank
def select(F, valid, mild, effort, base, pairs, reference, weights, n_ego=3,
           *, include_increment=True, fallback=True):
    """All inputs describe predicted trajectories. Do not feed measured outcomes.
    F, valid, mild, effort: B x A. base: B integer indices (continuation).
    pairs: B x branches x A x pairs (ego pairs first),
    reference: B x branches x 1 x pairs. weights: B x branches.
    Keep the primary decision if it fails to reach the risk budget.
    Returns chosen index, ego-only index, N and P for each candidate.
    """
    F=np.asarray(F,float)
    b,a=F.shape
    valid=np.broadcast_to(np.asarray(valid,bool),F.shape)
    mild=np.broadcast_to(np.asarray(mild,bool),F.shape)
    effort=np.broadcast_to(np.asarray(effort,float),F.shape)
    base=np.asarray(base)
    weights=np.asarray(weights,float)
    pairs=np.asarray(pairs,float)
    reference=np.asarray(reference,float)
    if base.shape!=(b,) or base.dtype.kind not in 'iu' or np.any((base<0)|(base>=a)):
        raise ValueError('invalid continuation indices')
    rows=np.arange(b)
    if not np.all(mild[rows,base] & valid[rows,base]):
        raise ValueError('continuation must be feasible and mild')
    if pairs.ndim!=4 or pairs.shape[::2]!=(b,a) or weights.shape!=pairs.shape[:2] or reference.shape!=pairs[:,:,:1].shape or not 0<n_ego<pairs.shape[-1]:
        raise ValueError('invalid branch or pair axes')
    if not np.isfinite(effort).all() or np.any(effort<0):
        raise ValueError('invalid control cost')
    if not all(np.all((0<=x)&(x<=1)) for x in (F,pairs,reference,weights)) or not np.allclose(weights.sum(1),1.,rtol=0,atol=1.e-7):
        raise ValueError('risk scores must lie in [0,1] and branch weights must sum to one')
    k,r,N,P=rank(F,valid,mild,effort,base,pairs,reference,weights,'res' if include_increment else 'resplain',n_ego)
    if fallback:k=np.where(F[rows,r]>.05,r,k)
    return k,r,N,P

