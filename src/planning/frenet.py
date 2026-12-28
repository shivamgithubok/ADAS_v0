"""Frenet path: a smooth curve from the car to the centre of a chosen lane.

The path is built in road coordinates (s along the lane, d across it) and then
placed on the tracked lane geometry, so it follows curves exactly:

    d(t)  quintic from the car's offset to 0 (the target lane centre), zero
          lateral speed and acceleration at both ends: the smoothest move that
          gets there in T (Werling et al., ICRA 2010)
    s(t)  constant acceleration from the planner, never reversing
    x(t)  = lane_centre(y) + d(t),  y = s(t)

Output has the same layout as the template planner, (N, 3) of x, y, t, so the
camera band and 3D scene draw it unchanged.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def quintic_unit(u: np.ndarray) -> np.ndarray:
    """0 -> 1 with zero first and second derivative at both ends."""
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)


def lateral_duration(d0: float, speed_mps: float, base_s: float, min_s: float,
                     max_lat_acc: float) -> float:
    """How long the lateral move takes: slower at low speed, capped by lateral accel."""
    t = base_s if speed_mps >= 15.0 else base_s + (15.0 - speed_mps) * 0.08
    # Quintic peak lateral acceleration is 5.77 * |d0| / T^2.
    t_acc = np.sqrt(5.77 * abs(d0) / max(max_lat_acc, 1e-3))
    return float(max(min_s, t, t_acc))


def frenet_path(center_x: Callable[[np.ndarray], np.ndarray], speed_mps: float,
                accel: float, horizon_s: float = 3.0, steps: int = 12,
                lat_time_s: float = 4.0, start_x: float = 0.0) -> np.ndarray:
    """(steps, 3) x, y, t from the car (at ``start_x``, y=0) toward the lane centre."""
    t = np.linspace(horizon_s / steps, horizon_s, steps)
    v = max(0.0, float(speed_mps))
    a = float(accel)
    t_stop = v / -a if a < 0 else np.inf
    tt = np.minimum(t, t_stop)
    y = v * tt + 0.5 * a * tt ** 2
    # A stopping path still needs ground under it to draw; keep it at least 1 m.
    y = np.maximum(y, np.linspace(1.0 / steps, 1.0, steps))
    d0 = float(start_x) - float(center_x(np.array([0.0]))[0])
    d = d0 * (1.0 - quintic_unit(t / max(lat_time_s, 1e-3)))
    x = center_x(y) + d
    return np.stack([x, y, t], axis=1)
