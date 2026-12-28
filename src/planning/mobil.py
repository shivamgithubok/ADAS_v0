"""MOBIL lane-change decision, adapted to a front camera.

MOBIL (Kesting, Treiber and Helbing 2007) changes lane when

    incentive:  a_target - a_current > threshold     (the other lane is clearly better)
    safety:     nobody has to brake harder than b_safe because of the change

Both accelerations come from IDM, so "better" means "I could drive faster
there", in m/s^2. The threshold gives built-in hysteresis: a lane must be
clearly better, not marginally, so the decision does not flicker.

Front camera only: the vehicle that would end up behind us in the target lane
is not visible, so the rear half of MOBIL's safety check cannot run. Instead
the target lane must be empty beside and just ahead of us, the lead there must
leave a time gap, and every suggestion is advisory ("check mirror").

``LaneChangeAdvisor`` adds the timing a driver display needs: an incentive
must persist before it is shown, a shown suggestion is held for a while, and
one the driver does not take is withdrawn and that side cools down.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from src.planning.config import MOBILConfig


@dataclass(frozen=True)
class LaneOption:
    """What the planner knows about one adjacent lane this frame."""

    side: int                 # -1 left, +1 right
    exists: bool              # the lane is there (line seen or a car drives in it)
    crossable: bool           # the line between us may be crossed (dashed / unknown)
    line: str                 # line type, for the explanation
    accel: float              # IDM acceleration if we were in that lane, m/s^2
    lead_gap_m: Optional[float]
    lead_thw_s: Optional[float]
    side_blocked: bool        # a vehicle beside or just ahead in that lane


def evaluate(option: LaneOption, a_current: float, cfg: MOBILConfig):
    """(ok, gain, reason) for changing into ``option``."""
    name = "left" if option.side < 0 else "right"
    gain = option.accel - a_current
    if not option.exists:
        return False, gain, f"no {name} lane"
    if not option.crossable:
        return False, gain, f"{option.line} line on the {name}"
    if option.side_blocked:
        return False, gain, f"vehicle beside on the {name}"
    if option.accel < -cfg.safe_decel:
        return False, gain, f"{name} lane would need braking {option.accel:.1f} m/s²"
    if option.lead_thw_s is not None and option.lead_thw_s < cfg.min_lead_gap_s:
        return False, gain, f"{name} gap {option.lead_thw_s:.1f} s too short"
    if a_current > cfg.min_impediment:
        return False, gain, "own lane not slowing us"
    if gain <= cfg.gain_threshold:
        return False, gain, f"{name} lane not better ({gain:+.1f} m/s²)"
    return True, gain, f"{name} lane better by {gain:+.1f} m/s²"


class LaneChangeAdvisor:
    """Turns per-frame MOBIL verdicts into a steady, advisory suggestion."""

    def __init__(self, cfg: MOBILConfig = MOBILConfig()):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.shown = 0                 # side currently suggested (0 none)
        self._shown_t = 0.0
        self._cand = 0
        self._cand_t = 0.0
        self._cool: Dict[int, float] = {-1: 0.0, 1: 0.0}

    def update(self, ok: Dict[int, bool], gain: Dict[int, float], dt: float,
               ego_lane_changed: bool = False) -> int:
        """Side to suggest this frame: -1, +1 or 0."""
        c = self.cfg
        for s in (-1, 1):
            self._cool[s] = max(0.0, self._cool[s] - dt)

        if self.shown:
            self._shown_t += dt
            if ego_lane_changed:               # driver took it: done
                self.shown, self._cand = 0, 0
                return 0
            if self._shown_t > c.timeout_s:    # driver did not take it: quiet both sides
                self._cool = {-1: c.cooldown_s, 1: c.cooldown_s}
                self.shown, self._cand = 0, 0
                return 0
            if not ok.get(self.shown, False) and self._shown_t >= c.min_show_s:
                self.shown, self._cand = 0, 0
                return 0
            if not ok.get(self.shown, False) and gain.get(self.shown, 0.0) < 0.0:
                # The lane turned worse than ours (or unsafe): withdraw at once.
                self.shown, self._cand = 0, 0
            return self.shown

        sides = [s for s in (-1, 1) if ok.get(s, False) and self._cool[s] <= 0.0]
        best = max(sides, key=lambda s: gain.get(s, 0.0)) if sides else 0
        if best == 0:
            self._cand, self._cand_t = 0, 0.0
            return 0
        if best == self._cand:
            self._cand_t += dt
        else:
            self._cand, self._cand_t = best, dt
        if self._cand_t >= c.suggest_hold_s:
            self.shown, self._shown_t = best, 0.0
        return self.shown
