"""Template trajectory planner (LSS-style "Shoot" step) and safe-driving-area display.

    templates.py      sample many ego paths, K-means them into templates
    cost_map.py       hand-built ground cost: lanes, road edges, predicted vehicles
    scene_context.py  slow scene tags (e.g. from Laya) that widen safety margins
    planner.py        score templates, pick the cheapest, decide keep/change/slow
    render.py         draw the plan on the camera frame and in the 3D scene
    config.py         every tunable

Advisory only: the cluster is SAE Level 0 and never steers or brakes.
"""

from src.planning.config import DEFAULT_CONFIG, PlannerConfig
from src.planning.planner import PlanResult, TrajectoryPlanner
from src.planning.scene_context import SceneContext, SceneSource

__all__ = [
    "DEFAULT_CONFIG", "PlannerConfig", "PlanResult", "TrajectoryPlanner",
    "SceneContext", "SceneSource",
]
