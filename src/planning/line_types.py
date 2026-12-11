"""May the ego lane's lines be crossed? From the lane model's category head.

Each raw lane proposal carries 21 category logits (``src/inference/lane_category``).
A proposal is matched to the nearest tracked boundary of ``LaneWorld``, and a
smoothed vote per physical boundary decides its type:

    dashed   white dash / double white dash, or the dashed half on our side
    solid    white solid lines, the solid half on our side
    yellow   any yellow line: opposing traffic on US roads, never suggest crossing
    edge     curbside / road edge
    unknown  not matched or not confident yet

Votes are keyed by road-fixed boundary id (``boundary_ids``), so they follow
the physical line through an ego lane change.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from src.inference.lane_category import proposal_category, proposal_mean_x
from src.tracking.lane_world import boundary_ids

TYPES = ("dashed", "solid", "yellow", "edge")
MATCH_M = 0.9          # proposal to boundary distance for a match
NEAR_YS = np.array([5, 10, 15, 20, 25, 30, 35, 40], dtype=np.float64)


def line_type(category_id: int, side: int) -> Optional[str]:
    """Type of a line as seen from the ego lane. ``side`` -1 left line, +1 right line."""
    c = int(category_id)
    if c in (1, 3):
        return "dashed"
    if c in (2, 4):
        return "solid"
    if 7 <= c <= 12:
        return "yellow"
    if c == 20:
        return "edge"
    # Mixed doubles: the half nearer the ego lane decides.
    # 5 white left-dash right-solid, 6 white left-solid right-dash.
    if c == 5:
        return "solid" if side < 0 else "dashed"
    if c == 6:
        return "dashed" if side < 0 else "solid"
    return None


class LineTypeVoter:
    def __init__(self, alpha: float = 0.25, min_conf: float = 0.5):
        self.alpha = float(alpha)
        self.min_conf = float(min_conf)
        self.reset()

    def reset(self) -> None:
        self._votes: Dict[int, Dict[str, float]] = {}

    def update(self, world, proposals: Optional[Sequence]) -> Dict[int, str]:
        """Type of the ego lane's left (-1) and right (+1) lines this frame."""
        if world is None or not getattr(world, "valid", False):
            return {-1: "unknown", 1: "unknown"}
        ids = boundary_ids(world.ego_lane_id)
        obs: Dict[int, str] = {}
        # The worker passes an (N, 86) NumPy array: never test it with "or".
        rows = [] if proposals is None else list(proposals)
        for p in rows:
            row = np.asarray(p)
            if row.ndim != 1 or row.shape[0] < 86:
                continue                    # not a raw proposal (e.g. simulation arrays)
            mx = proposal_mean_x(row)
            if mx is None:
                continue
            best, best_d = None, MATCH_M
            for k in (-1, 1):
                d = abs(mx - float(np.mean(world.boundary_x(k, NEAR_YS))))
                if d < best_d:
                    best, best_d = k, d
            if best is None:
                continue
            cid, _prob, _role = proposal_category(row)
            t = line_type(cid, best)
            if t is not None:
                obs[best] = t

        for k, t in obs.items():
            v = self._votes.setdefault(ids[k], {n: 0.0 for n in TYPES})
            for n in TYPES:
                v[n] = (1.0 - self.alpha) * v[n] + (self.alpha if n == t else 0.0)

        out = {}
        for k in (-1, 1):
            v = self._votes.get(ids[k])
            if not v:
                out[k] = "unknown"
                continue
            name, score = max(v.items(), key=lambda kv: kv[1])
            out[k] = name if score >= self.min_conf else "unknown"
        return out

    @staticmethod
    def crossable(t: str, allow_unknown: bool) -> bool:
        return t == "dashed" or (t == "unknown" and allow_unknown)
