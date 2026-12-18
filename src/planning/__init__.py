"""Safe-path planning for the cluster display. Two interchangeable planners.

behavior (default) -- IDM + MOBIL + Frenet path
    idm.py            following / braking acceleration (physical, no weights)
    mobil.py          lane-change incentive and safety, with display timing
    frenet.py         smooth quintic path to the chosen lane centre
    line_types.py     dashed / solid / yellow / curb per ego line (lane category head)
    track_filter.py   ignores young tracks' lateral speed, smooths velocities
    behavior_planner.py

templates -- LSS-style "Shoot" step
    templates.py      sample many ego paths, K-means them into templates
    cost_map.py       hand-built ground cost: lanes, road edges, predicted vehicles
    planner.py        score templates, pick the cheapest

Shared: config.py (every tunable), scene_context.py (scene tags such as rain,
e.g. from Laya), render.py (camera band and 3D-scene rows).

Both planners expose ``update(lane_world, objects, speed_mps, dt, scene=None,
proposals=None) -> PlanResult``. Pick one with ``PlannerConfig.kind`` or the
``ADAS_PLANNER_KIND`` environment variable.

Advisory only: the cluster is SAE Level 0 and never steers or brakes.
"""

import os

from src.planning.config import DEFAULT_CONFIG, PlannerConfig
from src.planning.planner import PlanResult, TrajectoryPlanner
from src.planning.scene_context import SceneContext, SceneSource

PLANNER_KINDS = ("behavior", "templates")


def planner_kind(planner) -> str:
    """"behavior" or "templates" for a planner made by make_planner."""
    return "templates" if isinstance(planner, TrajectoryPlanner) else "behavior"


def make_planner(kind: str = None, cfg: PlannerConfig = DEFAULT_CONFIG, scene=None):
    """Build the configured planner. ``kind`` > ADAS_PLANNER_KIND > cfg.kind."""
    kind = (kind or os.environ.get("ADAS_PLANNER_KIND") or cfg.kind).strip().lower()
    # K-means template planner is parked. The Qwen trajectory strip takes that
    # place for now; the safe-place band stays on IDM + MOBIL.
    # if kind == "templates":
    #     return TrajectoryPlanner(cfg, scene=scene)
    if kind in ("behavior", "templates"):
        from src.planning.behavior_planner import BehaviorPlanner
        return BehaviorPlanner(cfg, scene=scene)
    raise ValueError(f"unknown planner kind {kind!r}; use one of {PLANNER_KINDS}")


__all__ = [
    "DEFAULT_CONFIG", "PlannerConfig", "PlanResult", "TrajectoryPlanner",
    "SceneContext", "SceneSource", "make_planner", "planner_kind", "PLANNER_KINDS",
]
