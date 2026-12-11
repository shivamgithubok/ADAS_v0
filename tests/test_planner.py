"""Unit tests for the template trajectory planner (src/planning).

Run:  python -m pytest -q tests/test_planner.py
"""

import dataclasses
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.planning import SceneContext, TrajectoryPlanner  # noqa: E402
from src.planning.config import DEFAULT_CONFIG, TemplateConfig  # noqa: E402
from src.planning.cost_map import CostMap, RoadModel, obstacles_from_objects  # noqa: E402
from src.planning.planner import LEVEL_SAFE, LEVEL_WARNING  # noqa: E402
from src.planning.templates import TemplateBank, kmeans  # noqa: E402
from src.tracking.lane_world import LaneWorldState  # noqa: E402

V = 25.0           # ego speed, m/s (90 km/h)
DT = 1.0 / 15.0


def world(seen_left=True, seen_right=True, c2=0.0):
    return LaneWorldState(
        valid=True, held=False, confidence=1.0, c1=0.0, c2=c2, c3=0.0,
        offsets=(-5.55, -1.85, 1.85, 5.55),
        measured=(seen_left, True, True, seen_right),
        seen=(seen_left, True, True, seen_right),
    )


def car(tid, z, lane=0, vy=0.0, vx=0.0, x=None, label="car"):
    return {"track_id": tid, "label": label, "Z_3d": z,
            "X_3d": lane * 3.7 if x is None else x,
            "vx": vx, "vy": vy, "lane_index": lane}


_DEFAULT = object()


def plan(objs, w=_DEFAULT, frames=6, v=V, scene=None):
    p = TrajectoryPlanner()
    w = world() if w is _DEFAULT else w
    out = None
    for _ in range(frames):
        out = p.update(w, objs, v, DT, scene=scene)
    return out


# ----------------------------------------------------------------- templates
def test_kmeans_separates_clusters():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.1, (50, 2))
    b = rng.normal(5, 0.1, (50, 2))
    centres, labels = kmeans(np.vstack([a, b]), 2, 20, rng)
    assert len(set(labels[:50])) == 1 and len(set(labels[50:])) == 1
    assert labels[0] != labels[-1]
    assert sorted(np.round(centres[:, 0])) == [0.0, 5.0]


def test_template_bank_covers_lane_changes_and_braking():
    bank = TemplateBank(TemplateConfig())
    ts = bank.get(V)
    assert ts.k >= 30
    assert ts.xy.shape[1:] == (12, 2)
    assert (ts.lat < -2.5).any() and (ts.lat > 2.5).any()      # both lane changes
    assert (np.abs(ts.lat) < 0.5).any()                          # keep lane
    assert ts.acc.min() < -2.5                                   # a braking template
    assert np.all(np.diff(ts.xy[..., 1], axis=1) >= -1e-9)       # never reverses
    assert bank.get(V) is ts                                     # cached per bin


# ------------------------------------------------------------------ cost map
def test_cost_map_road_and_object_terms():
    road = RoadModel.from_lane_world(world(), left_open=True, right_open=False)
    empty = CostMap(road, [], V)
    assert empty.evaluate(0.0, 10.0, 0.0) < 0.05        # ego lane centre
    assert 0.1 < empty.evaluate(-1.85, 10.0, 0.0) < 1.0  # on the line to the open lane
    assert empty.evaluate(-3.7, 10.0, 0.0) < 0.3         # open left lane centre
    assert empty.evaluate(4.5, 10.0, 0.0) > 5.0          # right lane is closed

    obs = obstacles_from_objects([car(1, 20.0)], V)
    cm = CostMap(road, obs, V)
    near = cm.evaluate(0.0, 10.0, 0.0)
    far = cm.evaluate(0.0, -10.0, 0.0)
    in_car = cm.evaluate(0.0, 21.0, 0.0)
    assert near > far                                    # halo ahead of the car
    assert in_car > 20.0
    # The car moves at ego speed, so after 2 s it is 50 m further on.
    assert cm.evaluate(0.0, 21.0, 2.0) < 1.0


# ------------------------------------------------------------------- planner
def test_free_road_keeps_lane():
    out = plan([])
    assert out.valid
    assert out.decision == "keep"
    assert out.level == LEVEL_SAFE
    assert abs(out.path[-1, 0]) < 0.6
    assert out.n_safe > 5


def test_slow_lead_changes_to_open_lane():
    # Lead 25 m ahead, 10 m/s slower; right lane occupied alongside.
    objs = [car(1, 25.0, lane=0, vy=-10.0), car(2, 6.0, lane=1, vy=0.0)]
    out = plan(objs)
    assert out.decision == "left", out.summary()
    assert out.path[-1, 0] < -2.0


def test_boxed_in_brakes():
    objs = [car(1, 14.0, lane=0, vy=-12.0),
            car(2, 2.0, lane=-1), car(3, 2.0, lane=1)]
    out = plan(objs)
    assert out.decision in ("brake", "slow"), out.summary()
    assert out.accel < -1.0


def test_cut_in_moves_away_or_slows():
    # Car in the right lane 18 m ahead moving into the ego lane.
    objs = [car(1, 18.0, lane=1, vx=-1.6, vy=-3.0)]
    out = plan(objs, w=world(seen_left=True, seen_right=True))
    assert out.decision in ("left", "slow", "brake"), out.summary()


def test_closed_lane_is_never_chosen():
    objs = [car(1, 22.0, lane=0, vy=-12.0)]
    out = plan(objs, w=world(seen_left=False, seen_right=False))
    assert out.lane_target == 0
    assert out.decision in ("slow", "brake"), out.summary()


def test_rain_widens_margins():
    objs = [car(1, 30.0, lane=0, vy=-3.0)]
    clear = plan(objs)
    rain = plan(objs, scene=SceneContext.from_tags(["rain"]))
    assert rain.scene_label == "rain"
    assert rain.cost >= clear.cost - 1e-9
    assert rain.n_safe <= clear.n_safe


def test_follows_a_curve():
    w = world(c2=0.002)
    out = plan([], w=w)
    # The path's end sits on the bent lane centre, not straight ahead.
    y = out.path[-1, 1]
    centre = float(w.center_x(y))
    assert centre > 5.0
    assert abs(out.path[-1, 0] - centre) < 0.8


def test_idle_without_speed_or_when_stopped():
    p = TrajectoryPlanner()
    assert not p.update(world(), [], None).valid
    assert p.update(world(), [], 0.2).reason == "stopped"


def test_no_lane_world_assumes_ego_lane():
    out = plan([car(1, 15.0, lane=0, vy=-12.0)], w=None)
    assert out.valid
    assert out.lane_target == 0
    assert "no lanes" in out.reason


def test_runs_fast_enough():
    objs = [car(i, 10.0 + 6 * i, lane=(i % 3) - 1, vy=-2.0) for i in range(12)]
    # Steady state: the background warm-up would compete for the CPU here.
    p = TrajectoryPlanner(dataclasses.replace(DEFAULT_CONFIG, prebuild_templates=False))
    p.update(world(), objs, V, DT)          # builds the template bin
    ms = [p.update(world(), objs, V, DT).compute_ms for _ in range(20)]
    assert float(np.median(ms)) < 15.0


def test_warning_level_when_everything_is_blocked():
    objs = [car(1, 4.0, lane=0, vy=-15.0), car(2, 0.5, lane=-1), car(3, 0.5, lane=1)]
    out = plan(objs)
    assert out.level == LEVEL_WARNING, out.summary()


def test_unfollowed_lane_change_is_dropped():
    """An advisory lane change the driver does not take must not stick (GRMN6693)."""
    p = TrajectoryPlanner()
    w = world()
    blocked = [car(1, 25.0, lane=0, vy=-10.0), car(2, 6.0, lane=1)]
    for _ in range(8):
        out = p.update(w, blocked, V, DT)
    assert out.decision == "left", out.summary()
    # The lead speeds up and the car stays in its lane: back to keep lane.
    clear = [car(1, 40.0, lane=0, vy=0.0)]
    for _ in range(8):
        out = p.update(w, clear, V, DT)
    assert out.decision == "keep", out.summary()
    assert out.terms["consistency"][out.best_index] <= 0.15 * 0.6 + 1e-9
    assert abs(out.path[-1, 0]) < 0.6        # back on the lane centre, not a nudge


def test_one_noisy_frame_does_not_flip_the_label():
    p = TrajectoryPlanner()
    w = world()
    for _ in range(6):
        out = p.update(w, [], V, DT)
    assert out.decision == "keep"
    # One frame of a phantom slow car right ahead, then gone.
    p.update(w, [car(1, 22.0, lane=0, vy=-10.0)], V, DT)
    assert p.last.decision == "keep", p.last.summary()
    out = p.update(w, [], V, DT)
    assert out.decision == "keep"


def test_cost_terms_sum_to_total():
    out = plan([car(1, 25.0, lane=0, vy=-6.0)])
    total = sum(v for v in out.terms.values())
    assert np.allclose(total, out.all_cost)
