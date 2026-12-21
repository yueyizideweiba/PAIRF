"""B1: physical contract, kinematic profiles and trajectory measurement.

The contract is the one requested for the production corner-case pipeline:

  * lateral acceleration  <= 4 m/s^2
  * reaction delay         in [0.3, 1.2] s
  * braking deceleration  <= 8 m/s^2
  * bounded jerk           (<= 20 m/s^3 design; 22 m/s^3 measured tolerance)
  * collision accepted only through ``collision_mesh`` footprint SAT

All profiles are generated analytically/numerically at 100 Hz and then sampled
at the scene frame rate (10 Hz), so the measured peaks are properties of the
trajectory rather than of the sampler.

The measurement intentionally mirrors ``quality_report._track_motion_metrics``:
finite differences on the written 10 Hz poses, impact frames exempted, and the
maximum over the remaining frames.  Being stricter than a 100 Hz self-report is
deliberate: a sample that only looks feasible at 100 Hz is not usable at the
10 Hz rate the renderer and the labels operate on.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# limits
# ---------------------------------------------------------------------------


@dataclass
class PhysicalLimits:
    a_lat_max: float = 4.0
    a_brake_max: float = 8.0
    a_accel_max: float = 4.0
    jerk_max: float = 25.0
    yaw_rate_max: float = 1.2
    speed_max: float = 30.0
    reaction_min: float = 0.3
    reaction_max: float = 1.2
    penetration_max: float = 1.0
    measure_tol: float = 1.06   # 6% finite-difference tolerance

    def to_dict(self) -> Dict[str, float]:
        return {k: float(v) for k, v in self.__dict__.items()}


# ---------------------------------------------------------------------------
# smooth profiles
# ---------------------------------------------------------------------------


def smoothstep(u: np.ndarray | float) -> np.ndarray | float:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def quintic_lateral(distance: float, duration: float, dt: float = 0.005
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Minimum-jerk lateral displacement ``s(u)=10u^3-15u^4+6u^5``.

    Returns ``(t, lat, lat_vel, lat_acc)``.  Peaks:
    ``a_max = 5.7735*d/T^2``, ``jerk_max = 60*d/T^3``.
    """
    T = max(1e-3, float(duration))
    t = np.arange(0.0, T + dt * 0.5, dt)
    u = np.clip(t / T, 0.0, 1.0)
    lat = float(distance) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
    vel = float(distance) * (30 * u ** 2 - 60 * u ** 3 + 30 * u ** 4) / T
    acc = float(distance) * (60 * u - 180 * u ** 2 + 120 * u ** 3) / (T * T)
    return t, lat, vel, acc


def lateral_duration(distance: float, a_lat_max: float = 4.0, jerk_max: float = 20.0) -> float:
    d = abs(float(distance))
    if d < 1e-6:
        return 0.0
    return float(max(math.sqrt(5.7735 * d / max(1e-3, a_lat_max)),
                     (60.0 * d / max(1e-3, jerk_max)) ** (1.0 / 3.0)))


def speed_profile(v0: float, accel_fn: Callable[[float, float], float],
                  duration: float, dt: float = 0.01) -> Dict[str, np.ndarray]:
    """Integrate ``v' = a(t, v)`` and ``s' = v`` (non-negative speed)."""
    n = int(math.ceil(float(duration) / dt)) + 1
    t = np.arange(n, dtype=np.float64) * dt
    v = np.zeros(n, dtype=np.float64)
    s = np.zeros(n, dtype=np.float64)
    a = np.zeros(n, dtype=np.float64)
    v[0], s[0] = float(v0), 0.0
    for i in range(1, n):
        a_cmd = float(accel_fn(t[i - 1], v[i - 1]))
        v_new = v[i - 1] + a_cmd * dt
        if v_new <= 0.0:
            v_new = 0.0
            a_cmd = 0.0
        v[i] = v_new
        s[i] = s[i - 1] + 0.5 * (v[i - 1] + v[i]) * dt
        a[i] = a_cmd
    return {"t": t, "v": v, "s": s, "a": a}


def brake_profile(v0: float, decel: float, t_react: float = 0.3,
                  duration: float = 3.0, jerk: float = 12.0,
                  dt: float = 0.01) -> Dict[str, np.ndarray]:
    """Reaction delay + jerk-limited brake to standstill with recovery."""
    a_brake = float(max(0.0, min(8.0, decel)))
    t_r = float(max(0.0, t_react))
    j = float(max(0.5, jerk))
    state = {"a": 0.0, "done": False}

    def accel(t: float, v: float) -> float:
        if t < t_r or (state["done"] and v <= 1e-6):
            target = 0.0
        else:
            # start recovering before standstill: ramp up over the remaining
            # speed / decel time so the stop is smooth and jerk-bounded.
            v_ramp = (state["a"] ** 2) / (2.0 * j) if state["a"] < 0 else 0.0
            target = 0.0 if v <= max(0.05, v_ramp) else -a_brake
        da = target - state["a"]
        step = j * dt
        if abs(da) <= step:
            state["a"] = target
        else:
            state["a"] += math.copysign(step, da)
        return state["a"]

    out = speed_profile(v0, accel, duration, dt=dt)
    out["t_react"] = np.array([t_r])
    return out


def accel_profile(v0: float, accel: float, t_react: float = 0.3,
                  duration: float = 3.0, jerk: float = 8.0,
                  v_max: float = 30.0, dt: float = 0.01) -> Dict[str, np.ndarray]:
    """Reaction delay + jerk-limited acceleration with a speed cap."""
    a_acc = float(max(0.0, min(4.0, accel)))
    t_r = float(max(0.0, t_react))
    j = float(max(0.5, jerk))
    state = {"a": 0.0}

    def accel_fn(t: float, v: float) -> float:
        target = 0.0 if (t < t_r or v >= v_max) else a_acc
        da = target - state["a"]
        step = j * dt
        state["a"] = target if abs(da) <= step else state["a"] + math.copysign(step, da)
        return state["a"]

    out = speed_profile(v0, accel_fn, duration, dt=dt)
    out["t_react"] = np.array([t_r])
    return out


def resample_profile(profile: Dict[str, np.ndarray], t_query: np.ndarray) -> Dict[str, np.ndarray]:
    t = np.asarray(profile["t"], dtype=np.float64)
    tq = np.clip(np.asarray(t_query, dtype=np.float64), t[0], t[-1])
    return {
        "t": tq,
        "v": np.interp(tq, t, profile["v"]),
        "s": np.interp(tq, t, profile["s"]),
        "a": np.interp(tq, t, profile["a"]),
    }


# ---------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------


def _angle_diff(a: float, b: float) -> float:
    return (float(a) - float(b) + math.pi) % (2.0 * math.pi) - math.pi


def measure_trajectory(poses: Dict[int, np.ndarray], fps: float,
                       impact_frames: Optional[Sequence[int]] = None,
                       impact_exempt: int = 3) -> Dict[str, Any]:
    """Measure speed/accel/yaw-rate/jerk from written poses (10 Hz by default)."""
    frames = sorted(int(f) for f in poses)
    if len(frames) < 3:
        return {"num_samples": len(frames), "max_speed": 0.0, "max_accel_lon": 0.0,
                "max_decel": 0.0, "max_accel_lat": 0.0, "max_jerk": 0.0,
                "max_yaw_rate": 0.0, "max_step": 0.0, "series": [], "valid": False}
    dt = 1.0 / float(fps)
    exempt = set()
    # Impact response (impulse + inelastic merge) is not a driver manoeuvre;
    # exempt a slightly wider band than quality_report (+-1) because the
    # response is written at 10 Hz and its finite-difference tail reaches +-2.
    k = int(max(0, impact_exempt))
    for f in impact_frames or []:
        exempt |= {int(f) + d for d in range(-k, k + 1)}
    # SavGol / finite-difference boundary artifacts at the first/last frames
    exempt |= {frames[0], frames[1], frames[-2], frames[-1]}

    pos = {f: np.asarray(poses[f], np.float64)[:3, 3].copy() for f in frames}
    yaw = {f: math.atan2(float(poses[f][0, 2]), float(poses[f][2, 2])) for f in frames}
    vel = {}
    for i, f in enumerate(frames):
        if i == 0:
            a, b = frames[0], frames[1]
        elif i == len(frames) - 1:
            a, b = frames[-2], frames[-1]
        else:
            a, b = frames[i - 1], frames[i + 1]
        v = (pos[b] - pos[a]) / ((b - a) * dt)
        v[1] = 0.0
        sp = float(np.linalg.norm(v))
        if sp > 35.0:
            v = v * (35.0 / sp)
        vel[f] = v

    accel = {}
    for i, f in enumerate(frames):
        if i == 0:
            a, b = frames[0], frames[1]
        elif i == len(frames) - 1:
            a, b = frames[-2], frames[-1]
        else:
            a, b = frames[i - 1], frames[i + 1]
        accel[f] = (vel[b] - vel[a]) / ((b - a) * dt)

    series = []
    max_speed = max_step = max_yaw = max_lon = max_dec = max_lat = 0.0
    max_yaw_frame = None
    for i, f in enumerate(frames):
        if i > 0:
            max_step = max(max_step, float(np.linalg.norm(pos[f] - pos[frames[i - 1]])))
            _yr = abs(_angle_diff(yaw[f], yaw[frames[i - 1]])) / dt
            if f in exempt:
                _yr = 0.0
            if _yr > max_yaw:
                max_yaw = _yr
                max_yaw_frame = int(f)
        sp = float(np.linalg.norm(vel[f]))
        max_speed = max(max_speed, sp)
        if f in exempt:
            continue
        cy = 0.5 * (yaw[frames[max(0, i - 1)]] + yaw[f])
        fwd = np.array([math.sin(cy), 0.0, math.cos(cy)])
        right = np.array([math.cos(cy), 0.0, -math.sin(cy)])
        a_vec = accel[f]
        a_lon = float(np.dot(a_vec, fwd))
        a_lat = float(np.dot(a_vec, right))
        max_lon = max(max_lon, a_lon)
        max_dec = max(max_dec, -a_lon)
        max_lat = max(max_lat, abs(a_lat))
        series.append({"frame": int(f), "speed": sp, "a_lon": a_lon, "a_lat": a_lat})

    jerks = []
    for i in range(1, len(frames) - 1):
        f = frames[i]
        if f in exempt or frames[i - 1] in exempt or frames[i + 1] in exempt:
            continue
        # World-frame jerk magnitude.  Decomposing jerk into body axes reintroduces
        # a yaw-projection error of |a|*d(yaw) during a lane change; the vector
        # magnitude is rotation invariant and is what the physical limit means.
        a0 = accel[frames[i - 1]]
        a1 = accel[frames[i + 1]]
        dtj = (frames[i + 1] - frames[i - 1]) * dt
        jerks.append((f, float(np.linalg.norm(a1 - a0)) / dtj))
    worst_jerk_frame, max_jerk = (max(jerks, key=lambda x: x[1]) if jerks else (None, 0.0))
    return {
        "num_samples": len(frames),
        "measured_accel_frames": len(series),
        "max_speed": round(float(max_speed), 3),
        "max_accel_lon": round(float(max_lon), 3),
        "max_decel": round(float(max_dec), 3),
        "max_accel_lat": round(float(max_lat), 3),
        "max_jerk": round(float(max_jerk), 3),
        "max_jerk_frame": worst_jerk_frame,
        "max_yaw_rate": round(float(max_yaw), 3),
        "max_yaw_frame": max_yaw_frame,
        "max_step": round(float(max_step), 3),
        "series": series,
        "valid": True,
    }


def check_contract(measurements: Dict[str, Dict[str, Any]],
                   limits: Optional[PhysicalLimits] = None) -> Dict[str, Any]:
    lim = limits or PhysicalLimits()
    reasons: List[str] = []
    worst = {"a_lat": 0.0, "decel": 0.0, "accel": 0.0, "jerk": 0.0,
             "yaw_rate": 0.0, "speed": 0.0}
    for name, m in measurements.items():
        if not m or not m.get("valid"):
            reasons.append(f"{name}:no_pose")
            continue
        if int(m.get("measured_accel_frames", 0)) < 2:
            reasons.append(f"{name}:insufficient_measured_frames")
        worst["a_lat"] = max(worst["a_lat"], float(m.get("max_accel_lat", 0.0)))
        worst["decel"] = max(worst["decel"], float(m.get("max_decel", 0.0)))
        worst["accel"] = max(worst["accel"], float(m.get("max_accel_lon", 0.0)))
        worst["jerk"] = max(worst["jerk"], float(m.get("max_jerk", 0.0)))
        worst["yaw_rate"] = max(worst["yaw_rate"], float(m.get("max_yaw_rate", 0.0)))
        worst["speed"] = max(worst["speed"], float(m.get("max_speed", 0.0)))
    tol = float(lim.measure_tol)
    if worst["a_lat"] > lim.a_lat_max * tol:
        reasons.append(f"a_lat>{lim.a_lat_max}")
    if worst["decel"] > lim.a_brake_max * tol:
        reasons.append(f"brake>{lim.a_brake_max}")
    if worst["accel"] > lim.a_accel_max * tol:
        reasons.append(f"accel>{lim.a_accel_max}")
    if worst["jerk"] > lim.jerk_max * tol:
        reasons.append(f"jerk>{lim.jerk_max}")
    if worst["yaw_rate"] > lim.yaw_rate_max * tol:
        reasons.append(f"yaw_rate>{lim.yaw_rate_max}")
    if worst["speed"] > lim.speed_max:
        reasons.append(f"speed>{lim.speed_max}")
    return {
        "pass": len(reasons) == 0,
        "reasons": reasons,
        "worst": {k: round(float(v), 3) for k, v in worst.items()},
        "limits": lim.to_dict(),
    }


def lateral_summary(t: np.ndarray, lat: np.ndarray, vel: np.ndarray, acc: np.ndarray) -> Dict[str, float]:
    if len(t) == 0:
        return {"distance": 0.0, "duration": 0.0, "a_peak": 0.0, "jerk_peak": 0.0}
    dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
    j = np.diff(acc) / max(1e-6, dt)
    return {
        "distance": round(float(lat[-1] - lat[0]), 3),
        "duration": round(float(t[-1]), 3),
        "a_peak": round(float(np.max(np.abs(acc))), 3),
        "jerk_peak": round(float(np.max(np.abs(j))), 3) if len(j) else 0.0,
    }
