"""Hand-built cost map in the ego ground frame.

LSS learns its bird's-eye cost map end to end. This one is built from rules on
top of what the pipeline already measures, which keeps it explainable:

* road    lane boundaries from ``LaneWorld``: leaving the known lanes is
          expensive, straddling a lane line costs a little, being outside the
          ego lane costs a little (so a lane change needs a reason);
* objects tracked vehicles from ``CIPOTracker``, moved forward with their
          measured velocity to the time the ego would reach each point, with a
          safety halo that grows with ego speed, scene margin and time.

``evaluate(x, y, t)`` takes arrays of any matching shape, so the planner scores
all templates in one call. ``grid`` rasterises the same function for debugging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.planning.config import CostConfig
from src.planning.scene_context import SceneContext

# Vehicle half sizes (width, length) by detector label, metres.
HALF_SIZE = {
    "car": (0.93, 2.3),
    "truck": (1.28, 5.5),
    "bus": (1.28, 6.0),
    "motorcycle": (0.45, 1.1),
    "bike": (0.45, 0.9),
    "bicycle": (0.45, 0.9),
    "person": (0.35, 0.35),
}
DEFAULT_HALF = (0.93, 2.3)


@dataclass(frozen=True)
class RoadModel:
    """Lane geometry the cost map needs, independent of the tracker classes.

    offsets: lateral offsets at y=0 of boundaries (-2, -1, +1, +2), metres
    c1..c3:  shared road shape s(y) = c1 y + c2 y^2 + c3 y^3 (see LaneWorld)
    left_open / right_open: whether the adjacent lane on that side is drivable
    """

    offsets: tuple = (-5.55, -1.85, 1.85, 5.55)
    c1: float = 0.0
    c2: float = 0.0
    c3: float = 0.0
    shape_max_y: float = 50.0
    left_open: bool = False
    right_open: bool = False
    valid: bool = False

    def shape(self, y):
        y = np.asarray(y, dtype=np.float64)
        yc = np.minimum(y, self.shape_max_y)
        curv = (self.c2 * yc ** 2 + self.c3 * yc ** 3
                + (2.0 * self.c2 * yc + 3.0 * self.c3 * yc ** 2) * (y - yc))
        return self.c1 * y + curv

    def boundary(self, k: int, y):
        return self.offsets[(-2, -1, 1, 2).index(int(k))] + self.shape(y)

    def lane_index(self, x: float, y: float) -> int:
        """0 ego lane, -1 left, +1 right, +-2 beyond."""
        b = [float(self.boundary(k, y)) for k in (-2, -1, 1, 2)]
        if b[1] <= x <= b[2]:
            return 0
        if x < b[1]:
            return -1 if x >= b[0] else -2
        return 1 if x <= b[3] else 2

    @classmethod
    def from_lane_world(cls, world, left_open: bool, right_open: bool,
                        shape_max_y: float = 50.0) -> "RoadModel":
        if world is None or not getattr(world, "valid", False):
            return cls()
        return cls(
            offsets=tuple(float(o) for o in world.offsets),
            c1=float(world.c1), c2=float(world.c2), c3=float(world.c3),
            shape_max_y=float(shape_max_y),
            left_open=bool(left_open), right_open=bool(right_open), valid=True,
        )


@dataclass(frozen=True)
class Obstacle:
    """One tracked vehicle in the ego frame at t=0, with absolute forward speed."""

    x: float            # lateral centre, m
    y: float            # range to its rear, m
    vx: float           # lateral speed, m/s
    vy_abs: float       # forward speed over the ground, m/s
    half_w: float
    half_l: float
    track_id: int = -1


def obstacles_from_objects(objs: Sequence[dict], ego_speed_mps: float,
                           max_range_m: float = 90.0) -> List[Obstacle]:
    """Tracker dicts (X_3d, Z_3d, vx, vy relative) -> ground-frame obstacles."""
    out = []
    v_ego = max(0.0, float(ego_speed_mps or 0.0))
    for o in objs or []:
        try:
            x = float(o.get("X_3d", 0.0))
            z = float(o.get("Z_3d", 0.0))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(x) or not np.isfinite(z) or z <= 0.0 or z > max_range_m:
            continue
        hw, hl = HALF_SIZE.get(str(o.get("label", "car")).lower(), DEFAULT_HALF)
        out.append(Obstacle(
            x=x, y=z,
            vx=float(o.get("vx", 0.0) or 0.0),
            vy_abs=v_ego + float(o.get("vy", 0.0) or 0.0),   # vy is relative to ego
            half_w=hw, half_l=hl,
            track_id=int(o.get("track_id", -1) or -1),
        ))
    return out


class CostMap:
    def __init__(self, road: RoadModel, obstacles: Sequence[Obstacle],
                 ego_speed_mps: float, scene: Optional[SceneContext] = None,
                 cfg: CostConfig = CostConfig()):
        self.road = road
        self.obstacles = list(obstacles)
        self.v = max(0.0, float(ego_speed_mps or 0.0))
        self.scene = scene or SceneContext()
        self.cfg = cfg

    # ------------------------------------------------------------- terms
    def road_cost(self, x, y):
        c = self.cfg
        r = self.road
        hw = c.ego_half_width_m
        b_l2, b_l1 = r.boundary(-2, y), r.boundary(-1, y)
        b_r1, b_r2 = r.boundary(1, y), r.boundary(2, y)
        left_edge = b_l2 if r.left_open else b_l1
        right_edge = b_r2 if r.right_open else b_r1

        # Distance from the car's side to the nearer road edge (inside >= 0).
        d = np.minimum(x - hw - left_edge, right_edge - x - hw)
        out = np.where(d < 0.0, c.w_offroad * (1.0 + (-d)), 0.0)
        soft = (d >= 0.0) & (d < c.edge_soft_m)
        out = out + np.where(soft, 0.25 * c.w_offroad * (1.0 - d / c.edge_soft_m) ** 2, 0.0)

        # Interior lane lines: only those between drivable lanes.
        s2 = 2.0 * c.line_sigma_m ** 2
        if r.left_open:
            out = out + c.w_line * np.exp(-((x - b_l1) ** 2) / s2)
        if r.right_open:
            out = out + c.w_line * np.exp(-((x - b_r1) ** 2) / s2)
        out = out + np.where((x < b_l1) | (x > b_r1), c.w_other_lane, 0.0)

        # Lane-centre pull, toward the nearest centre of a drivable lane.
        d_c = np.abs(x - 0.5 * (b_l1 + b_r1))
        if r.left_open:
            d_c = np.minimum(d_c, np.abs(x - 0.5 * (b_l2 + b_l1)))
        if r.right_open:
            d_c = np.minimum(d_c, np.abs(x - 0.5 * (b_r1 + b_r2)))
        out = out + c.w_center * d_c ** 2
        return out

    def object_cost(self, x, y, t):
        c = self.cfg
        out = np.zeros(np.broadcast(x, y, t).shape, dtype=np.float64)
        if not self.obstacles:
            return out
        m = float(self.scene.margin_scale)
        hw_e, hl_e = c.ego_half_width_m, c.ego_half_length_m
        s_lat = c.lat_margin_m * m + c.sigma_growth_per_s * t
        s_lon = (c.lon_margin_m + c.lon_margin_per_mps * self.v) * m + 3.0 * c.sigma_growth_per_s * t
        for ob in self.obstacles:
            ox = ob.x + ob.vx * t
            oy = ob.y + ob.vy_abs * t            # rear bumper of the other car
            gx = np.abs(x - ox) - (hw_e + ob.half_w)
            # The point is the ego front; the ego body runs 2*hl_e behind it.
            gy = np.maximum(oy - y, (y - 2.0 * hl_e) - (oy + 2.0 * ob.half_l))
            hit = (gx < 0.0) & (gy < 0.0)
            gxp, gyp = np.maximum(gx, 0.0), np.maximum(gy, 0.0)
            out = out + c.w_proximity * np.exp(-(gxp / s_lat) ** 2 - (gyp / s_lon) ** 2)
            out = out + np.where(hit, c.w_collision, 0.0)
        return out

    def evaluate(self, x, y, t):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        return self.road_cost(x, y) + self.object_cost(x, y, t)

    def grid(self, x_range=(-9.0, 9.0), y_range=(0.0, 60.0), res_m=0.5, t=0.0) -> Dict:
        """Rasterised cost at one instant, for plots and debugging."""
        xs = np.arange(x_range[0], x_range[1] + 1e-9, res_m)
        ys = np.arange(y_range[0], y_range[1] + 1e-9, res_m)
        gx, gy = np.meshgrid(xs, ys)
        return {"xs": xs, "ys": ys, "cost": self.evaluate(gx, gy, np.full_like(gx, t))}
