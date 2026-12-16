"""Turn a /predict JSON body into the PlanResult the cluster already draws.

Qwen-Drive's ego frame matches the history the server builds: x forward, y to
the left, heading. The cluster draws x to the right and y forward
(src/planning/config.py). The third column of a plan path is time, seconds.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.planning.planner import LEVEL_SAFE, PlanResult

# A returned point this far ahead counts as a path. Nearer than this is the bumper.
_MIN_AHEAD_M = 2.0
_MIN_STEP_M = 0.05
# The server does not send the sample period. 0.5 s matches a short horizon of
# a handful of points; the drawers use position, not this time column.
_POINT_DT_S = 0.5

_NAV = {0: "straight", 1: "left", 2: "right"}


def _as_trajs(body: dict) -> np.ndarray:
    raw = body.get("trajectories")
    if raw is None and body.get("trajectory") is not None:
        raw = [body["trajectory"]]
    trajs = np.asarray(raw if raw is not None else [], dtype=np.float64)
    if trajs.ndim == 2:
        trajs = trajs[None, ...]
    if trajs.ndim != 3 or trajs.shape[0] < 1 or trajs.shape[1] < 2 or trajs.shape[-1] < 2:
        raise ValueError(f"trajectories have shape {trajs.shape}")
    return trajs


def to_cluster_xy(traj: np.ndarray) -> np.ndarray:
    """(T, 2+) Qwen points -> (M, 2) cluster points that move forward."""
    forward = np.asarray(traj[:, 0], dtype=np.float64)
    left = np.asarray(traj[:, 1], dtype=np.float64)
    xy = np.column_stack([-left, forward])
    kept = []
    last_y = -1e9
    for point in xy:
        if point[1] > last_y + _MIN_STEP_M:
            kept.append(point)
            last_y = float(point[1])
    if not kept:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(kept, dtype=np.float64)


def qwen_to_plan(body: dict) -> PlanResult:
    """One /predict body. Invalid when the path never leaves the bumper."""
    reasoning = str(body.get("reasoning") or "").strip()
    nav = int(body.get("nav") or 0)
    nav_name = _NAV.get(nav, "straight")
    speed = body.get("ego_speed")
    latency = float(body.get("latency_ms") or 0.0)
    try:
        trajs = _as_trajs(body)
    except (TypeError, ValueError) as exc:
        return PlanResult(
            valid=False, reason="empty", text="Qwen —", explain=reasoning or str(exc),
            planner="qwen", compute_ms=latency, scene_label="monocular",
        )

    chosen = to_cluster_xy(trajs[0])
    if len(chosen) < 2 or float(chosen[-1, 1]) < _MIN_AHEAD_M:
        return PlanResult(
            valid=False, reason="no forward path", text="Qwen —",
            explain=reasoning, planner="qwen", compute_ms=latency,
            scene_label="monocular", n_total=int(trajs.shape[0]),
        )

    times = np.arange(1, len(chosen) + 1, dtype=np.float64) * _POINT_DT_S
    path = np.column_stack([chosen, times])
    alts = []
    for extra in trajs[1:]:
        alt = to_cluster_xy(extra)
        if len(alt) >= 2 and float(alt[-1, 1]) >= _MIN_AHEAD_M:
            alts.append(alt)

    speed_v = float(speed) if isinstance(speed, (int, float)) else 0.0
    return PlanResult(
        valid=True,
        path=path,
        level=LEVEL_SAFE,
        decision="keep" if nav == 0 else nav_name,
        text=f"Qwen · {nav_name}",
        explain=reasoning,
        lane_target={1: -1, 2: 1}.get(nav, 0),
        n_safe=1 + len(alts),
        n_total=int(trajs.shape[0]),
        alternatives=alts,
        scene_label="monocular",
        speed_bin_mps=speed_v,
        compute_ms=latency,
        planner="qwen",
    )


def reasoning_line(body: Optional[dict], fallback: str = "") -> str:
    if not body:
        return fallback
    text = str(body.get("reasoning") or "").strip()
    return text or fallback
