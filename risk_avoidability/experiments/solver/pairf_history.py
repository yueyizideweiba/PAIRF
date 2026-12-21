"""Causal delayed-IDM diagnostic for the calibrated four-vehicle simulator.

Tracks are aligned with the road (metres, 25 Hz). Frame zero must precede
the first response and its rear speed is the free-speed proxy. This test
rejects mismatches. It cannot establish identity of a driver model.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class HistoryEvidence:
    accepted: np.ndarray
    lag_ticks: np.ndarray
    informative: np.ndarray
    rms: np.ndarray


def follower_evidence(prefix):
    """Inspect observed [episode, time, E/F/R/C, x/y/vx/vy/yaw] only.

    Supply .accepted as the evidence argument to pairf_reselection.reselect.
    The test is meaningful only with observed pre-response history. Do not
    synthesize the history by extrapolating the first observed speed.
    """
    x = np.asarray(prefix, dtype=float)
    if x.ndim != 4 or x.shape[2:] != (4, 5) or x.shape[1] == 0:
        raise ValueError("expected [batch, positive time, 4, 5]")
    n, steps = x.shape[:2]
    if steps < 5:
        return HistoryEvidence(np.zeros(n, bool), np.full(n, -1),
                               np.zeros(n, int), np.full(n, np.inf))
    inputs = x[:, :, :3, :3]
    available = np.isfinite(inputs).all(axis=(1, 2, 3))
    states = np.where(available[:, None, None, None], inputs, 0.)
    rear = states[:, :, 2, 2]
    acceleration = np.diff(rear, axis=1) / .04
    detectable = np.abs(acceleration) > .15
    onset = detectable.argmax(axis=1)
    ego, front, behind = np.moveaxis(states[:, :-1], 2, 0)
    follows_ego = (ego[..., 0] > behind[..., 0]) & (np.abs(ego[..., 1]) < 1.85)
    leader = np.where(follows_ego[..., None], ego, front)
    v = behind[..., 2]
    closing = v - leader[..., 2]
    spacing = np.maximum(1., leader[..., 0] - behind[..., 0])
    desired = 10. + 1.5 * v + v * closing / np.sqrt(60.)
    ratio = v / np.maximum(.5, rear[:, :1])
    model = np.clip(3. * (1. - ratio**4 - (desired / spacing)**2), -6., 3.)
    ticks = np.arange(steps - 1) - onset[:, None]
    prediction = np.take_along_axis(model, np.maximum(0, ticks), axis=1)
    use = (ticks >= 0) & (v > .5)
    error = np.sum(use * (acceleration - prediction)**2, axis=1)
    rms = np.sqrt(error / np.maximum(1, use.sum(axis=1)))
    count = (use & (np.abs(prediction) > .15) & (np.abs(prediction) < 5.85)).sum(axis=1)
    found = available & detectable.any(axis=1)
    accepted = found & (onset <= 31) & (count >= 4) & (rms <= .15)
    return HistoryEvidence(accepted, np.where(found, onset, -1), count,
                           np.where(found & use.any(1), rms, np.inf))
