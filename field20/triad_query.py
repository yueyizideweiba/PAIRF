"""One observed state, one action menu. No logged future or labels are accepted."""
import numpy as np
from decision import select
from maneuver import poses, road_test, transformed, quadrature, B, L, comfort

def evaluate(ego, neighbors, forecasts, surface, *, budget=.05, gamma=.02, eta=.02, samples=128, screen=True):
    """Score stationary-origin decisions on a supplied drivable polygon.

    neighbors and forecasts use the same track IDs. The latter map to
    (8x15x2 means, 8x15x3 covariances, 9 probabilities incl. miss).
    Array axes for contact/introduced/eliminated are delay, action, neighbor.
    road_modes maps each screened ID to the feasible-mode Boolean vector,
    or None for non-applicable motion. All-false means the original
    distribution was retained. The map is empty if screening is disabled.
    A missing action indicates an invalid straight-hold reference.
    """
    if not neighbors or set(neighbors)!=set(forecasts):
        raise ValueError('Expected at least one neighbor with matching forecasts')
    ids=sorted(neighbors)
    from recheck import gate
    checked={}
    def weights(i):
        xy,cv,p=forecasts[i]
        updated,valid=gate(surface,neighbors[i],xy,p)
        checked[i]=valid
        return xy,cv,updated
    if screen:
        forecasts={i:weights(i) for i in ids}
    pose=poses([ego])
    road,_=road_test([ego],pose,surface)
    parts=[(ego,neighbors[i],forecasts[i],None,None) for i in ids]
    q,_=transformed(parts,pose,np.zeros(len(ids),int))
    r,h=[v[...,0].clip(0,1).reshape(-1,2,20).transpose(1,2,0)
         for v in quadrature(q,[[0.,0.]],samples,transitions=True)]
    loss=r-r[:,:1]
    removed=h-loss
    if np.any(removed < -1e-5) or np.any(h>r+1e-5):
        raise ArithmeticError('Inconsistent paired probabilities')
    w=(1-(1-r).prod(-1)).max(0)
    maximum=h.max((0,2))
    stage,base,chosen=select(w[None],maximum[None],road,budget=budget,gamma=gamma,eta=eta)
    def index(j):return None if j[0]<0 else int(j[0])
    return dict(ids=ids,road_modes=checked,contact=r,introduced=h,eliminated=removed.clip(0,1),
                worst=w,max_transfer=maximum,net=loss.max((0,2)),
                actions=np.column_stack([B,L]),road=road[0],comfort=comfort.copy(),
                phase=index(stage),baseline=index(base),action=index(chosen),
                positions=pose[0][0],headings=pose[1][0])
