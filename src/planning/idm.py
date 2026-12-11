"""Intelligent Driver Model: the acceleration a careful driver would choose.

    a = a_max * [1 - (v/v0)^delta - (s*/s)^2]
    s* = s0 + v*T + v*dv / (2*sqrt(a_max*b))

v ego speed, v0 desired speed, s gap to the lead (bumper to bumper), dv closing
speed (v - v_lead), T time headway, s0 standstill gap. Without a lead only the
free-road term remains. Treiber, Hennecke and Helbing, Phys. Rev. E 62 (2000).

The output has physical meaning: about -2 m/s^2 is comfortable braking,
below -3.5 m/s^2 is hard braking. The behaviour planner reads "slow down"
and "brake" straight from it, so there is no weight to tune.
"""

from __future__ import annotations

import math
from typing import Optional

from src.planning.config import IDMConfig


def desired_gap(v: float, dv: float, cfg: IDMConfig, margin: float = 1.0) -> float:
    """s*: the gap IDM wants. ``margin`` (scene context, e.g. rain) stretches it."""
    s0 = cfg.min_gap_m * margin
    T = cfg.time_headway_s * margin
    return s0 + max(0.0, v * T + v * dv / (2.0 * math.sqrt(cfg.a_max * cfg.b_comf)))


def cah_accel(v: float, gap_m: float, v_lead: float) -> float:
    """Constant-acceleration heuristic: braking that just avoids contact (lead keeps its speed)."""
    s = max(0.1, float(gap_m))
    v_lead = max(0.0, float(v_lead))
    if v_lead < 0.1:
        return -v * v / (2.0 * s)          # stopped lead: stop within the gap
    if v_lead >= v:
        return 0.0                          # opening
    return -((v - v_lead) ** 2) / (2.0 * s)


def idm_accel(v: float, v0: float, gap_m: Optional[float], v_lead: Optional[float],
              cfg: IDMConfig = IDMConfig(), margin: float = 1.0) -> float:
    """IDM (or its ACC variant) acceleration, m/s^2. ``gap_m`` None means no lead."""
    v = max(0.0, float(v))
    v0 = max(0.1, float(v0))
    free = 1.0 - (v / v0) ** cfg.delta
    if gap_m is None or v_lead is None:
        a = cfg.a_max * free
    else:
        s = max(0.1, float(gap_m))
        s_star = desired_gap(v, v - float(v_lead), cfg, margin)
        a = cfg.a_max * (free - (s_star / s) ** 2)
        c = float(cfg.coolness)
        if c > 0.0:
            a_cah = min(cfg.a_max, cah_accel(v, s, v_lead))
            if a < a_cah:
                b = cfg.b_comf
                a = (1.0 - c) * a + c * (a_cah + b * math.tanh((a - a_cah) / b))
    return float(max(cfg.a_min, min(cfg.a_max, a)))


def time_to_collision(gap_m: Optional[float], closing_mps: float) -> float:
    """Seconds until contact at the current closing speed (inf when opening)."""
    if gap_m is None or closing_mps <= 0.1:
        return math.inf
    return max(0.0, float(gap_m)) / float(closing_mps)
