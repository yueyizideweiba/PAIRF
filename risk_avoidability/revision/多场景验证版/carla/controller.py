"""Town10HD brake-only adaptation. State is the lane coordinate of each vehicle.
Arrays order E (ego), F (lead or crossing), R (following E), T (following R)."""

import numpy as np

dt = 0.05
length = 4.79178
DELAYS = np.array([[0.3, 0.6], [0.4, 0.8], [0.5, 1.0], [0.6, 1.2]])
BRAKES = np.repeat([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], 3)
BRAKES = np.r_[0.0, BRAKES]
LAG = np.r_[0.0, np.tile([0.0, 0.3, 0.6], 7)]


def follow(g, gv, dv, br):
    return np.clip(0.95 * br + 0.35 * dv + 0.04 * (gv - g), 0.0, 4.0)
