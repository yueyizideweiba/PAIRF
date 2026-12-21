"""Known-intent CARLA ablation with route-projected response rollouts."""

import numpy as np
from controller import BRAKES, LAG, DELAYS, length, follow
from roads27 import axis


def maxgap(X, Y, A, x, y, a, half_length=length / 2, w=1.09):
    # 2 identical model3 OBBs, maximum gap across both axes of each vehicle
    dx = X - x
    dy = Y - y
    ca, sa = np.cos(A), np.sin(A)
    cb, sb = np.cos(a), np.sin(a)
    u = np.abs(ca * cb + sa * sb)
    v = np.abs(ca * sb - sa * cb)
    front = (
        np.maximum(abs(ca * dx + sa * dy), abs(cb * dx + sb * dy))
        - half_length * (1 + u)
        - w * v
    )
    side = (
        np.maximum(abs(ca * dy - sa * dx), abs(cb * dy - sb * dx))
        - w * (1 + u)
        - half_length * v
    )
    return np.maximum(front, side)


def choose(h, refs, gaps, mode):
    immediate = True
    extended = True
    # Diagnose repeated postponement under receding-horizon control.
    # The same seven non-zero brake levels and coasting remain available.
    lag = LAG[LAG == 0.0] if immediate else LAG
    levels = BRAKES[LAG == 0.0] if immediate else BRAKES
    horizon = 85 if extended else 65
    n = len(levels)
    lags = np.rint(DELAYS / 0.1).astype(int)
    prev = np.asarray(h[::-2][:13][::-1])[:, :, :3]
    s = np.zeros((13 + horizon, len(lags), n, 3, 3))
    s[:13] = np.pad(prev, ((13 - len(prev), 0), (0, 0), (0, 0)), mode="edge")[
        :, None, None
    ]
    rr = np.arange(len(lags))[:, None]
    z = np.arange(2)
    for j in range(13, 13 + horizon):
        p, v, b = s[j - 1].transpose(2, 0, 1, 3)
        m = s[j - 1 - lags, rr]
        q, w, u = m.transpose(3, 0, 2, 1, 4)
        g = q[:, :, z, z] - q[:, :, z, z + 1] - length
        dv = w[:, :, z, z + 1] - w[:, :, z, z]
        a = follow(g, gaps, dv, u[:, :, z, z])
        bnew = s[j, :, :, 2]
        bnew[:, :, 0] = levels * ((j - 13) * 0.1 >= lag)
        bnew[:, :, 1:] = a
        vnew = s[j, :, :, 1] = np.maximum(0, v - bnew * 0.1)
        s[j, :, :, 0] = p + 0.05 * (v + vnew)
    x = s[13:, :, :, 0]
    positions = [np.moveaxis(axis(refs[j], x[:, :, :, j]), -1, 0) for j in range(3)]
    ts = 0.1 * np.arange(1, 1 + horizon)[:, None, None]
    for j in range(3, len(refs)):
        st, w, b = h[-1][:, j]
        positions.append(np.moveaxis(axis(refs[j], st + ts * w), -1, 0))
    # Other vehicles are exogenous, so pairs among them cannot vary between actions.
    pairs = [(i, j) for i in range(3) for j in range(i + 1, len(refs))]
    cube=np.stack([maxgap(*positions[i], *positions[j]) for i,j in pairs],axis=-1)
    d=cube.min(axis=0)
    risk = 0.5 * (d <= 0) + 0.5 * np.clip(1.0 - d / 1.0, 0.0, 1.0)
    e = risk[:, :, : len(refs) - 1]
    bg = risk[:, :, len(refs) - 1 :]
    F = e.max(-1).mean(0)
    fee = 0.008 * np.maximum(0.0, x[64, 0, 0, 0] - x[64, 0, :, 0]) + 0.0001 * levels**2
    ok = (levels <= 2) if ((F <= 0.05) & (levels <= 2)).any() else np.ones(n, bool)
    eligible = ok & (F <= (0.05 if F.min() <= 0.05 else F.min() + 0.02))
    r = 0 if F[0] <= 0.05 else int(np.where(eligible, F + fee, np.inf).argmin())
    ok &= (F <= F[r]) & ~((e >= 1.0) & (e[:, [r]] < 1.0)).any((0, 2))
    if F[r] > 0.05:
        ok &= np.arange(n) == r
    gap=cube[:,:,:,len(refs)-1:]
    rj=.5*(gap<=0.)+.5*np.clip(1.-gap,0.,1.)
    # Per response, only coordinates whose risk can change across eligible actions.
    active=np.ptp(rj[:,:,ok],axis=2,keepdims=True)>1.e-9
    atom=rj*active
    base=atom[:,:,[0],:]
    C=np.minimum(atom,base).max(axis=(0,3))
    X=np.maximum(atom-base,0.).max(axis=(0,3))
    R=atom.max(axis=(0,3))
    assert np.all(R<=C+X+1e-10) and np.all(C+X-R<=np.minimum(C,X)+1e-10)
    N=C.mean(0);P=X.mean(0);D=R.mean(0)
    # Same risk locations as temporal scores. Integrate time *before* pairing.
    marginal=atom.max(axis=0)
    earlier=np.minimum(marginal,marginal[:,0:1]).max(-1).mean(0)+np.maximum(marginal-marginal[:,0:1],0).max(-1).mean(0)
    V=dict(ego=0.,noP=N,full=N+P,direct=D,early=earlier)[mode]
    J=F+fee+V
    k=int(np.where(ok,J,np.inf).argmin())
    if not active.any() or mode=='ego':k=r
    assert ok[k]
    return float(levels[k]),dict(k=k,r=r,F=F.tolist(),N=N.tolist(),P=P.tolist(),D=D.tolist(),before=earlier.tolist(),eligible=ok.tolist(),cost=fee.tolist())
