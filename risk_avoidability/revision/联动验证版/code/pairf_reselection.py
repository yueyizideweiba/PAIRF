"""PAIRF proposal selection for the four-vehicle study.

This module only ranks predictions. It never reads simulator scenario IDs,
future measurements or collision logs. Each output indexes an ego proposal.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Selection:
    ego: np.ndarray
    chosen: np.ndarray
    eligible: np.ndarray
    common: np.ndarray
    increment: np.ndarray


def upper_quarter(values, weights):
    """Mean of the highest 25% of probability mass, including fractional atoms."""
    order = np.argsort(-values, axis=1)
    mass = np.take_along_axis(weights[:, :, None], order, axis=1)
    before = np.cumsum(mass, axis=1) - mass
    take = np.minimum(mass, np.maximum(0., .25 - before))
    return 4 * (take * np.take_along_axis(values, order, axis=1)).sum(1)


def reselect(ego_score, pairs, reference, weights, valid, mild, cost, steering,
             *, priority=None, evidence=True, mode='tail', ego_pairs=3):
    """Rank proposals on common response branches. Index zero is continuation.

    ego_score, valid: [batch, actions]. pairs: [batch, branches, actions,
    pairs], with all ego pairs first. reference: same, one action. The
    independent counterfactual reference differs from the ego-only action.
    weights: [batch, branches]. mild, cost, steering and priority are vectors
    over the candidate library. Pass evidence=False (or one bool per batch
    element) to retain ego-only decisions under uncertain follower dynamics.
    Scores use s=1 at contact and s=.5*max(0,1-gap/1.5) for a positive gap.
    """
    if mode not in ('tail', 'mean', 'without', 'direct', 'ego'):
        raise ValueError('unsupported aggregation')
    F, s, h, w = [np.asarray(x, float) for x in (ego_score, pairs, reference, weights)]
    valid, mild, turn = [np.asarray(x, bool) for x in (valid, mild, steering)]
    c = np.asarray(cost, float)
    if F.ndim != 2 or s.ndim != 4:
        raise ValueError('expected batched proposals')
    n, m = F.shape
    rows = np.arange(n)
    if (not m or not 0 < ego_pairs < s.shape[-1] or valid.shape != F.shape
            or s.shape[::2] != F.shape or h.shape != s[:, :, :1].shape
            or w.shape != s.shape[:2] or any(x.shape != (m,) for x in (mild, turn, c))):
        raise ValueError('invalid batch, branch, proposal or vehicle dimensions')
    order = np.arange(m) if priority is None else np.asarray(priority)
    if (order.shape != (m,) or order.dtype.kind not in 'iu'
            or not np.array_equal(np.sort(order), np.arange(m))):
        raise ValueError('priority must be a permutation')
    if (not all(np.all((x >= 0.) & (x <= 1.)) for x in (s, h, F, w))
            or not np.allclose(w.sum(1), 1., atol=1e-7, rtol=0)
            or not valid[:, 0].all() or not mild[0] or turn[0]
            or not np.isfinite(c).all() or (c < 0).any()):
        raise ValueError('invalid scores, weights, costs or continuation action')
    def best(mask, value):
        return order[np.where(mask, value, np.inf)[:, order].argmin(1)]
    limit = .05
    mild_ok = (valid & mild & (F <= limit)).any(1)
    scope = valid & (~mild_ok[:, None] | mild)
    floor = np.where(valid, F, np.inf).min(1)
    cap = np.where(floor <= limit, limit, floor + .02)
    r = best(scope & (F <= cap[:, None]), F + c)
    r = np.where(F[:, 0] <= limit, 0, r)
    original = F[rows, r, None]
    allowance = np.where(turn[r, None], limit, original)
    ok = scope & (F <= allowance) & (turn[r, None] | ~turn)
    own = s[:, :, :, :ego_pairs]
    anchor = own[rows, :, r][:, :, None, :]
    # Do not create a collision, or cross 0.30 m from the safe side.
    bad = ((own == 1) & (anchor < 1)) | ((own > .4) & (anchor <= .4))
    ok &= ~bad.any((1, 3))
    fallback = (original[:, 0] > limit) | ~np.broadcast_to(np.asarray(evidence, bool), (n,))
    ok[fallback] = np.arange(m) == r[fallback, None]
    bg, baseline = s[:, :, :, ego_pairs:], h[:, :, :, ego_pairs:]
    upper = np.where(ok[:, None, :, None], bg, -np.inf).max(2)
    lower = np.where(ok[:, None, :, None], bg, np.inf).min(2)
    variable = (upper - lower > 1e-9)[:, :, None, :]
    common = bg if mode == 'direct' else np.minimum(bg, baseline)
    N = (w[:, :, None] * (common * variable).max(-1)).sum(1)
    rise = (np.maximum(0., bg - baseline) * variable).max(-1)
    P = upper_quarter(rise, w)
    if mode == 'mean':
        P = (w[:, :, None] * rise).sum(1)
    if mode in ('without', 'direct', 'ego'):
        P.fill(0.)
    k = best(ok, F + c + N + P)
    k = np.where(variable.any((1, 2, 3)), k, r)
    if mode == 'ego':
        k = r.copy()
    return Selection(r, k, ok, N, P)
