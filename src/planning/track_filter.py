"""Input checks on tracked objects before the behaviour planner sees them.

The tracker's first frames of a track are its least reliable: the Kalman
velocity starts at zero and swings while it converges. On GRMN6693 a car in
the left lane showed 1.45 m/s lateral speed "toward us" on its first frames
and the old planner reacted to it. Here:

* a track must be seen ``min_frames`` before it counts at all;
* its lateral speed is ignored until it is ``lateral_trust_frames`` old, then
  clamped to a physical lane-change rate;
* its relative speed is reported as "same as ego" for ``long_trust_frames``:
  the tracker starts a track as a stationary object, which reads as closing
  at ego speed (GRMN6695: "closing 14.7 m/s" at 9 m, 2.2 m/s three frames on);
* both velocity components are smoothed per track, and once trusted the
  longitudinal one may change no faster than ``max_rel_accel``.

The planner keeps its own per-track frame count, so the tracker needs no change.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from src.planning.config import TrackFilterConfig


class TrackFilter:
    def __init__(self, cfg: TrackFilterConfig = TrackFilterConfig()):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._hist: Dict[int, dict] = {}

    def update(self, objects: Sequence[dict], dt: float) -> List[dict]:
        c = self.cfg
        out = []
        seen = set()
        for o in objects or []:
            try:
                tid = int(o.get("track_id", -1))
                x = float(o.get("X_3d", 0.0))
                z = float(o.get("Z_3d", 0.0))
                vx = float(o.get("vx", 0.0) or 0.0)
                vy = float(o.get("vy", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if not (np.isfinite(x) and np.isfinite(z)) or z <= 0.0 or z > c.max_range_m:
                continue
            h = self._hist.get(tid)
            if h is None or tid < 0:
                h = {"n": 0, "vx": vx, "vy": vy}
            h["n"] += 1
            h["unseen"] = 0.0
            a = c.vel_ema
            h["vx"] = a * vx + (1.0 - a) * h["vx"]
            vy_target = a * vy + (1.0 - a) * h["vy"]
            if h["n"] <= c.long_trust_frames:
                # Still converging: the tracker starts a track as a stationary
                # object (closing at ego speed), so follow the measurement freely.
                # Keep no memory of it: smoothing starts from the latest value.
                h["vy"] = vy
            else:
                # Relative speed cannot change faster than hard braking allows;
                # a bigger jump is a range glitch, not the lead braking.
                step = c.max_rel_accel * max(dt, 1e-3)
                h["vy"] = h["vy"] + float(np.clip(vy_target - h["vy"], -step, step))
            if tid >= 0:
                self._hist[tid] = h
                seen.add(tid)
            if h["n"] < c.min_frames:
                continue
            lat = 0.0
            if h["n"] >= c.lateral_trust_frames:
                lat = float(np.clip(h["vx"], -c.max_lateral_mps, c.max_lateral_mps))
            # A young track's relative speed is not known yet: report "same as
            # ego". The gap alone still makes IDM slow down for a close car.
            lon = float(h["vy"]) if h["n"] > c.long_trust_frames else 0.0
            clean = dict(o)
            clean.update(vx=lat, vy=lon, track_frames=h["n"])
            out.append(clean)

        for tid in list(self._hist):
            if tid not in seen:
                self._hist[tid]["unseen"] = self._hist[tid].get("unseen", 0.0) + dt
                if self._hist[tid]["unseen"] > c.forget_s:
                    del self._hist[tid]
        return out
