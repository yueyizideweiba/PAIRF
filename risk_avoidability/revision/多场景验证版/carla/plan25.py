"""CARLA ego-only adaptation. E followed by R,T. F is the nearest relevant front/cross obstacle.
Use independent coasting prediction for moving perpendicular vehicle and constant sensed deceleration
for a braking vehicle. Nominal spacings and following law are shared. Actual reaction delays are withheld.
"""

from controller import BRAKES, LAG, DELAYS, length, follow
import numpy as np


def select(F, valid, mild, cost, base, e, h, w, include_increment, mode):
    from choice15c import choose15

    if F.shape[0] != 1:
        raise ValueError("One CARLA world per decision is required")
    _, r = choose15(F, valid, mild, cost, base, F * 0, F * 0, "solo")
    ok = valid & (~(valid & mild & (F <= 0.05)).any(1)[:, None] | mild)
    ok &= (F <= F[:, r]) & ~((e[:, :, :, :3] >= 1.0) & (e[:, :, r, :3] < 1.0)).any(
        (1, 3)
    )
    if F[0, r[0]] > 0.05:
        ok &= (np.arange(F.shape[1]) == r[0])[None]
    assert np.allclose(w, 1.0 / e.shape[1])
    N = np.minimum(e[:, :, :, 3:], h[:, :, :, 3:]).max(-1).mean(1)
    x = np.maximum(0.0, e[:, :, :, 3:] - h[:, :, :, 3:]).max(-1)
    P = x.mean(1)
    total = F + cost + N + (P if include_increment else 0)
    if mode == "direct":
        total = F + cost + e[:, :, :, 3:].max(-1).mean(1)
    k = np.where(ok, total, np.inf).argmin(1)
    if mode == "ego":
        k = r

    assert ok[0, r[0]] and ok[0, k[0]]
    return k, r, N, P


def decide(h, gaps, mode, other):
    lags = np.rint(DELAYS / 0.1).astype(int)
    n = len(BRAKES)
    prev = np.asarray(h[::-2][:13][::-1])
    s = np.zeros((13 + 50, len(lags), n, 3, 4))
    s[:13] = np.pad(prev, ((13 - len(prev), 0), (0, 0), (0, 0)), mode="edge")[
        :, None, None, :, :
    ]
    rr = np.arange(len(lags))[:, None]
    e = np.array([0, 2])
    f = np.array([2, 3])
    for j in range(13, 63):
        p, v, b = s[j - 1].transpose(2, 0, 1, 3)
        m = s[j - 1 - lags, rr]
        q, w, u = m.transpose(3, 0, 2, 1, 4)
        z = np.arange(2)
        g = q[:, :, z, e] - q[:, :, z, f] - length
        dv = w[:, :, z, f] - w[:, :, z, e]
        a = follow(g, gaps, dv, u[:, :, z, e])
        bnew = s[j, :, :, 2]
        bnew[:, :, 0] = BRAKES * ((j - 13) * 0.1 >= LAG)
        bnew[:, :, 1] = h[-1][2, 1]
        bnew[:, :, 2:] = a
        vnew = s[j, :, :, 1] = np.maximum(0, v - bnew * 0.1)
        s[j, :, :, 0] = p + 0.05 * (v + vnew)
    x = s[13:, :, :, 0]
    d = x[:, :, :, [1, 0, 0, 1, 1, 2]] - x[:, :, :, [0, 2, 3, 2, 3, 3]] - length
    y, vy = other
    t = np.arange(1, 51)[:, None, None] * 0.1
    if abs(vy) > 3.0 or abs(y) > 6.0:
        for j, i in [(0, 0), (3, 2), (4, 3)]:
            d[:, :, :, j] = (
                np.maximum(abs(x[:, :, :, 1] - x[:, :, :, i]), abs(y + t * vy)) - 3.45
            )
    else:
        for j in [0, 3, 4]:
            d[:, :, :, j] = np.maximum(
                d[:, :, :, j], abs(y + np.clip(t, 0, 2) * vy) - 2.05
            )
    g = d.min(0)
    sc = (0.5 * (g <= 0) + 0.5 * np.clip(1.0 - g / 1.5, 0.0, 1.0))[None]
    F = sc[:, :, :, :3].max(-1).mean(1)
    k, r, N, P = select(
        F,
        np.ones_like(F, bool),
        BRAKES <= 2,
        0.008 * (np.maximum(0.0, x[-1, 0, 0, 0] - x[-1, 0, :, 0])) + 0.0001 * BRAKES**2,
        np.array([0]),
        sc,
        sc[:, :, :1],
        np.full((1, len(lags)), 1.0 / len(lags)),
        include_increment=mode != "noP",
        mode=mode,
    )
    # Reconstruct direct background scoring without changing online decisions.
    direct = sc[:, :, :, 3:].max(-1).mean(1)
    return float(BRAKES[k[0]] * (LAG[k[0]] == 0.0)), dict(
        direct=direct[0].tolist(),
        k=int(k[0]),
        r=int(r[0]),
        F=F[0].tolist(),
        N=N[0].tolist(),
        P=P[0].tolist(),
    )
