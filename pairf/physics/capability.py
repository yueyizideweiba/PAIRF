"""Conservative friction and actuation checks for the PAIRF three-second maneuver bank.

Inputs are predecision ego speed, road coverage and predicted scores. Replay
labels are intentionally absent. The bank is ordered exactly as in triad/maneuver.py.
"""
from dataclasses import dataclass
import numpy as np

BRAKE = np.tile([0., 2., 4., 6.], 5)
LATERAL = np.repeat([0., 1.8, -1.8, 3.5, -3.5], 4)
DELAY = np.asarray([.7, 1.1])
MILD = (BRAKE <= 2) & (abs(LATERAL) <= 1.8)
COMMAND = (BRAKE / 6)**2 + np.repeat([0., .25, .25, 1., 1.], 4)
ORDER = np.argsort(BRAKE**2 + LATERAL**2, kind='stable')
GRAVITY = 9.81
JERK = 20.


@dataclass(frozen=True)
class Demand:
    """Each array has shape (starts, 2 delays, 20 maneuvers), units m/s²."""
    longitudinal: np.ndarray
    lateral: np.ndarray
    combined: np.ndarray

    def screen(self, mu=.72, brake_cap=6., lateral_cap=3.5):
        """Return (joint feasibility mask, worst utilization) per proposal.

        mu and capabilities may be scalar or one value per start. The tolerance
        only handles arithmetic roundoff at exact contact with the boundary.
        """
        n = len(self.combined)
        def param(x):
            a = np.broadcast_to(np.asarray(x, dtype=float), (n,))
            if not np.isfinite(a).all():
                raise ValueError('nonfinite friction or acceleration limit')
            return a[:, None]
        mu, bx, ly = map(param, (mu, brake_cap, lateral_cap))
        if (mu <= 0).any() or (bx < 0).any() or (ly < 0).any():
            raise ValueError('expected positive friction and nonnegative capacity')
        rho = self.combined.max(axis=1) / (GRAVITY * mu)
        ok = ((self.longitudinal.max(axis=1) <= bx + 1.e-12)
              & (self.lateral.max(axis=1) <= ly + 1.e-12)
              & (rho <= 1. + 1.e-12))
        return ok, rho


def _envelope(v0, intervals):
    v = v0[:, None, None, None]
    b = BRAKE[None, None, :, None]
    l = np.abs(LATERAL)[None, None, :, None]
    t = np.linspace(0., 3., intervals+1)[None,None,None,:]
    u = np.maximum(t - DELAY[None,:,None,None], 0.)
    ramp = np.minimum(b / JERK, np.sqrt(2. * v / JERK))
    r = np.minimum(u, ramp)
    rem = np.maximum(v - .5 * JERK * ramp**2, 0.)
    h = np.minimum(np.maximum(u - ramp, 0.), rem / np.maximum(b, 1.e-12))
    # Actual traveled arc after the delay. The portion before the delay is straight.
    s = v*r - JERK*r**3/6. + rem*h - .5*b*h**2
    velocity = np.maximum(0., v - .5*JERK*r**2 - b*h)
    scale = np.maximum(2.*v, .001)
    kappa = np.minimum(.32 * np.pi / scale,
                       np.minimum(.12, l / np.maximum(v*v, 1.e-4)))
    q = np.clip(s / scale, 0., 1.)
    # Completely saturated at a stop or on the straight section after the turn.
    z = np.where(q == 1., 0., np.abs(np.sin(2.*np.pi*q)))
    peak = np.maximum(z[...,:-1], z[...,1:])
    for x in (.25,.75):
        peak = np.where((q[...,:-1] <= x) & (x <= q[...,1:]), 1., peak)
    # Speed never increases. Before stopping the magnitude of deceleration
    # never decreases. An interval straddling stop includes the left limit.
    ax = np.where(velocity[...,:-1] > 0., JERK*r[...,1:], 0.)
    ay = velocity[...,:-1]**2 * kappa * peak
    bound = np.hypot(ax, ay)
    return tuple(a.max(axis=-1) for a in (ax, ay, bound))


def envelopes(speed, intervals=75, chunk=128):
    """Enclose the continuous acceleration on each interval of the original grid."""
    v = np.atleast_1d(np.asarray(speed, dtype=float))
    if v.ndim != 1 or not v.size or not np.isfinite(v).all() or (v < 0).any():
        raise ValueError('expected a nonempty vector of nonnegative finite speeds')
    if intervals < 1 or chunk < 1:
        raise ValueError('intervals and chunk must be positive')
    groups = [_envelope(v[i:i+chunk], intervals) for i in range(0, len(v), chunk)]
    return Demand(*(np.concatenate(parts, axis=0) for parts in zip(*groups)))


@dataclass(frozen=True)
class Decision:
    selected: np.ndarray
    reference: np.ndarray
    grade: np.ndarray
    feasible: np.ndarray
    utilization: np.ndarray
    D_c: np.ndarray
    D_e: np.ndarray


def choose(F, H, road, demand, *, mu=.72, brake_cap=6., lateral_cap=3.5,
           eps=.05, coefficient=.008, use_utilization=True, cap=True):
    """Eq. (9). Road must cover both delays. F and H average the two margins.

    Restrict the comparison by masking out proposals in road before this call.
    Setting H to zero removes the induced-risk term. Switching off the physical
    cost leaves the hard friction and vehicle filters active.
    """
    F, H, road = np.asarray(F, float), np.asarray(H, float), np.asarray(road, bool)
    physics, rho = demand.screen(mu, brake_cap, lateral_cap)
    if F.shape != road.shape or H.shape != road.shape or physics.shape != road.shape:
        raise ValueError('expected identical (n, 20) proposal shapes')
    if not road[:,0].all():
        raise ValueError('comparison requires feasible straight continuation')
    if not (np.isfinite(F).all() and np.isfinite(H).all() and
            np.isfinite(coefficient) and 0 <= eps <= 1. and coefficient >= 0):
        raise ValueError('invalid risk, budget or cost')
    valid = road & physics
    dc = np.where(valid & MILD, F, np.inf).min(axis=1)
    de = np.where(valid, F, np.inf).min(axis=1)
    grade = np.select([F[:,0] <= eps, dc <= eps, de <= eps], [0, 1, 2], 3)
    threshold = np.where(de <= eps, eps, de + .02)
    admissible = valid & ((dc[:,None] > eps) | MILD) & (F <= threshold[:, None])
    admissible[grade == 0,1:] = False
    def best(mask, objective):
        if not mask.any(axis=1).all():
            raise RuntimeError('empty action set')
        return ORDER[np.where(mask, objective, np.inf)[:, ORDER].argmin(axis=1)]
    cost = coefficient * (COMMAND + (rho**2 if use_utilization else 0.))
    r = best(admissible, F + cost)
    if cap:
        admissible &= F <= F[np.arange(len(F)), r, None]
    selected = best(admissible, F + cost + H)
    return Decision(selected, r, grade, valid, rho, dc, de)


def plan(speed, road, w, wp, h, hp, **kwargs):
    """Entry point for the frozen trajectory predictor, with no replay labels."""
    scores = [np.asarray(a, float) for a in (w, wp, h, hp)]
    w, wp, h, hp = scores
    if ((w > wp+1.e-6).any() or (h > w+1.e-6).any() or (hp > wp+1.e-6).any()
        or min(a.min() for a in scores) < -1.e-6 or max(a.max() for a in scores) > 1.+1.e-6):
        raise ValueError('inconsistent contact and buffered scores')
    return choose(.5*(w+wp), .5*(h+hp), road, envelopes(speed), **kwargs)
