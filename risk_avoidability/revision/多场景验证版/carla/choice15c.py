import numpy as np


def choose15(F, valid, mid, cost, base, N, P, mode, eps=0.05, cap=0.02):
    n, m = F.shape
    i = np.arange(n)
    assert valid.any(1).all() and np.isfinite(F + P + N).all()
    soft = (valid & mid & (F <= eps)).any(1)
    scope = valid & (~soft[:, None] | mid)
    v = np.where(valid, F, np.inf).min(1)
    eligible = scope & (F <= np.where(v <= eps, eps, v + cap)[:, None])
    J = F + cost
    r = np.where(eligible, J, np.inf).argmin(1)
    r = np.where(valid[i, base] & (F[i, base] <= eps), base, r)
    ok = scope & (F <= F[i, r, None] + cap) & ((F[i, r, None] > eps) | (F <= eps))
    if "exchange" in mode:
        # Permit trading excess risk only if none of the actions meets the ego budget.
        # If the budget can be met the maneuver class and the budget remain binding.
        room = np.maximum(eps, F[i, r] + (0.10 if "tight" in mode else 0.3))
        room[F[i, r] <= eps] = eps
        ok = (
            scope
            & (F <= room[:, None])
            & (F + N <= F[i, r, None] + N[i, r, None] + 1e-10)
        )
    if "reserve" in mode:
        room = np.where(F[i, r] <= eps, eps, F[i, r] + 0.10)
        ok = scope & (F <= room[:, None])
    if "credit" in mode:
        # Only actual, paired reduction buys room above the usual 0.02 increment.
        # With lambda=0 both the credit and rank term vanish; the wider envelope
        # remains available as a separate ablation by omitting this constraint.
        drop = (P[i, r, None] - P).clip(min=0)
        if "zero" in mode:
            drop.fill(0.0)
        ok &= F <= F[i, r, None] + cap + drop
    if "free" not in mode:
        ok &= J + N <= J[i, r, None] + N[i, r, None] + 1e-10
    weight = 0 if "zero" in mode else 1
    if "hard" in mode:
        weight = 4
    if "half" in mode:
        weight = 0.5
    k = np.where(ok, J + N + weight * P, np.inf).argmin(1)
    if "solo" in mode:
        k = r
    assert ok[i, k].all()
    return k, r


def positive(edge, anchor, w, mode, direct=3):
    d = np.maximum(edge - anchor, 0.0)
    if "clear" in mode:
        d *= anchor.max(-1, keepdims=True) < 1.0
    if "bg" in mode:
        d = d[:, :, :, direct:]
    p = d.max(-1)
    if "tail" not in mode:
        return (w[:, :, None] * p).sum(1)
    ix = np.argsort(-p, axis=1)
    q = np.take_along_axis(w[:, :, None], ix, 1)
    mass = np.minimum(q, np.maximum(0.0, 0.25 - (np.cumsum(q, axis=1) - q)))
    return 4 * (mass * np.take_along_axis(p, ix, 1)).sum(1)
