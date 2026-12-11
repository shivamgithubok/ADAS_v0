"""Unit tests for the IDM + MOBIL + Frenet behaviour planner (src/planning).

Run:  python -m pytest -q tests/test_behavior_planner.py
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.planning import SceneContext, make_planner  # noqa: E402
from src.planning.behavior_planner import BehaviorPlanner  # noqa: E402
from src.planning.config import IDMConfig, MOBILConfig  # noqa: E402
from src.planning.frenet import frenet_path, quintic_unit  # noqa: E402
from src.planning.idm import idm_accel  # noqa: E402
from src.planning.line_types import line_type  # noqa: E402
from src.planning.mobil import LaneChangeAdvisor  # noqa: E402
from src.planning.planner import LEVEL_SAFE, LEVEL_WARNING  # noqa: E402
from src.planning.track_filter import TrackFilter  # noqa: E402
from src.tracking.lane_world import LaneWorldState  # noqa: E402

V = 25.0
DT = 1.0 / 15.0
YS = np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100],
              dtype=np.float64)


def world(seen_left=True, seen_right=True, c2=0.0, lane_changes=0):
    return LaneWorldState(
        valid=True, held=False, confidence=1.0, c1=0.0, c2=c2, c3=0.0,
        offsets=(-5.55, -1.85, 1.85, 5.55),
        measured=(seen_left, True, True, seen_right),
        seen=(seen_left, True, True, seen_right), lane_changes=lane_changes,
    )


def car(tid, z, lane=0, vy=0.0, vx=0.0, x=None, label="car"):
    return {"track_id": tid, "label": label, "Z_3d": z,
            "X_3d": lane * 3.7 if x is None else x,
            "vx": vx, "vy": vy, "lane_index": lane}


def proposal(x, category):
    """A raw 86-column lane row at constant lateral x with the given OpenLane category."""
    row = np.zeros(86)
    row[5:25] = x
    row[45:65] = 1.0
    logits = np.full(21, 0.01)
    logits[category] = 0.9
    row[65:86] = logits
    return row


def lines(left_cat=1, right_cat=1):
    return [proposal(-1.85, left_cat), proposal(1.85, right_cat)]


def run(objs, w=None, frames=20, v=V, props=None, scene=None, planner=None):
    p = planner or BehaviorPlanner()
    w = world() if w is None else w
    out = None
    for _ in range(frames):
        out = p.update(w, objs, v, DT, scene=scene, proposals=props)
    return out


# ------------------------------------------------------------------ models
def test_idm_free_road_and_hard_braking():
    cfg = IDMConfig()
    assert idm_accel(25, 26, None, None, cfg) > 0.0
    assert abs(idm_accel(25, 25, None, None, cfg)) < 1e-6
    # Stopped car 30 m ahead at 25 m/s: hard braking.
    assert idm_accel(25, 26, 30.0, 0.0, cfg) < -3.5
    # Same speed lead at a 2 s gap: roughly steady.
    assert abs(idm_accel(25, 26, 50.0, 25.0, cfg)) < 0.8


def test_quintic_and_frenet_path():
    assert quintic_unit(np.array([0.0]))[0] == 0.0
    assert quintic_unit(np.array([1.0]))[0] == 1.0
    p = frenet_path(lambda y: np.full_like(np.asarray(y, float), -3.7), 25.0, 0.0,
                    horizon_s=3.0, steps=12, lat_time_s=4.0)
    assert p.shape == (12, 3)
    assert p[0, 0] > -1.0 and p[-1, 0] < -2.5          # moves left smoothly
    assert np.all(np.diff(p[:, 0]) <= 1e-9)
    assert np.all(np.diff(p[:, 1]) > 0)


def test_line_type_sides():
    assert line_type(1, -1) == "dashed"
    assert line_type(2, 1) == "solid"
    assert line_type(7, -1) == "yellow"
    assert line_type(20, 1) == "edge"
    assert line_type(5, -1) == "solid" and line_type(5, 1) == "dashed"


def test_track_filter_ignores_young_lateral_speed():
    f = TrackFilter()
    out = f.update([car(1, 6.0, lane=-1, vx=1.5)], DT)
    assert out == []                                    # one frame: not trusted at all
    out = f.update([car(1, 6.0, lane=-1, vx=1.5)], DT)
    assert len(out) == 1 and out[0]["vx"] == 0.0        # young: no lateral speed
    for _ in range(10):
        out = f.update([car(1, 6.0, lane=-1, vx=1.5)], DT)
    assert out[0]["vx"] > 1.0


def test_advisor_holds_and_times_out():
    cfg = MOBILConfig()
    a = LaneChangeAdvisor(cfg)
    ok, gain = {-1: True, 1: False}, {-1: 1.0, 1: 0.0}
    assert a.update(ok, gain, DT) == 0                  # not yet: must persist
    side = 0
    for _ in range(int(cfg.suggest_hold_s / DT) + 1):
        side = a.update(ok, gain, DT)
    assert side == -1
    for _ in range(int(cfg.timeout_s / DT) + 2):
        side = a.update(ok, gain, DT)
    assert side == 0                                    # driver did not take it
    assert a.update(ok, gain, DT) == 0                  # cooling down


# ----------------------------------------------------------------- planner
def test_free_road_keeps_lane_on_centre():
    out = run([], props=lines())
    assert out.valid and out.planner == "behavior"
    assert out.decision == "keep" and out.level == LEVEL_SAFE
    assert np.all(np.abs(out.path[:, 0]) < 0.05)
    assert "clear" in out.explain


def test_slow_lead_changes_to_dashed_free_lane():
    objs = [car(1, 30.0, lane=0, vy=-8.0), car(2, 6.0, lane=1)]
    out = run(objs, props=lines(left_cat=1, right_cat=1))
    assert out.decision == "left", out.explain
    assert out.path[-1, 0] < -1.0
    assert "check mirror" in out.explain


def test_solid_line_blocks_the_change():
    objs = [car(1, 30.0, lane=0, vy=-8.0), car(2, 6.0, lane=1)]
    out = run(objs, props=lines(left_cat=2, right_cat=1))
    assert out.decision in ("slow", "brake"), out.explain
    assert "solid line on the left" in out.explain


def test_yellow_line_never_crossed():
    objs = [car(1, 30.0, lane=0, vy=-8.0)]
    out = run(objs, w=world(seen_right=False), props=lines(left_cat=8, right_cat=2))
    assert out.lane_target == 0, out.explain


def test_vehicle_alongside_blocks_the_change():
    objs = [car(1, 30.0, lane=0, vy=-8.0), car(2, 4.0, lane=-1), car(3, 4.0, lane=1)]
    out = run(objs, props=lines())
    assert out.lane_target == 0, out.explain
    assert "vehicle beside" in out.explain


def test_one_noisy_cut_in_frame_is_ignored():
    p = BehaviorPlanner()
    w = world()
    for _ in range(10):
        p.update(w, [], V, DT, proposals=lines())
    # A brand-new track beside us claiming 1.5 m/s toward our lane (GRMN6693).
    out = p.update(w, [car(9, 6.0, lane=-1, vx=1.5)], V, DT, proposals=lines())
    out = p.update(w, [car(9, 6.0, lane=-1, vx=1.5)], V, DT, proposals=lines())
    assert out.decision == "keep", out.explain


def test_sustained_cut_in_becomes_the_lead():
    p = BehaviorPlanner()
    w = world()
    out = None
    for i in range(20):
        # Slower car in the right lane drifting into ours, 12 m ahead.
        out = p.update(w, [car(9, 12.0, lane=1, x=3.7 - 0.1 * i, vx=-1.5, vy=-5.0)],
                       V, DT, proposals=lines())
    assert out.decision in ("slow", "brake"), out.explain
    assert out.accel < -1.0


def test_stopped_traffic_is_a_warning():
    out = run([car(1, 20.0, lane=0, vy=-V)], w=world(seen_left=False, seen_right=False))
    assert out.level == LEVEL_WARNING
    assert out.decision == "brake"


def test_unfollowed_suggestion_is_withdrawn():
    objs = [car(1, 30.0, lane=0, vy=-8.0)]
    p = BehaviorPlanner()
    out = run(objs, props=lines(), planner=p, frames=12)
    assert out.decision == "left"
    out = run(objs, props=lines(), planner=p, frames=int(7.0 / DT))
    assert out.lane_target == 0, out.explain            # timed out, cooling down


def test_curve_path_on_lane_centre():
    w = world(c2=0.002)
    out = run([], w=w, props=lines())
    for x, y, _t in out.path:
        assert abs(x - float(w.center_x(y))) < 0.05


def test_no_lanes_never_changes_lane():
    out = run([car(1, 25.0, lane=0, vy=-10.0)], w=LaneWorldState())
    assert out.valid and out.lane_target == 0
    assert "no lanes" in out.reason


def test_rain_brakes_earlier():
    objs = [car(1, 35.0, lane=0, vy=-4.0)]
    clear = run(objs, w=world(seen_left=False, seen_right=False))
    rain = run(objs, w=world(seen_left=False, seen_right=False),
               scene=SceneContext.from_tags(["rain"]))
    assert rain.accel < clear.accel


def test_idle_and_factory():
    p = make_planner("behavior")
    assert not p.update(world(), [], None).valid
    assert p.update(world(), [], 0.2).reason == "stopped"
    assert make_planner("templates").__class__.__name__ == "TrajectoryPlanner"


def test_fast():
    objs = [car(i, 8.0 + 6 * i, lane=(i % 3) - 1, vy=-2.0) for i in range(12)]
    p = BehaviorPlanner()
    p.update(world(), objs, V, DT, proposals=lines())
    ms = [p.update(world(), objs, V, DT, proposals=lines()).compute_ms for _ in range(50)]
    assert float(np.median(ms)) < 3.0, np.median(ms)
    assert math.isfinite(float(np.max(ms)))


def test_raw_proposal_array_from_the_worker():
    """The worker hands an (N, 86) NumPy array, not a list (GRMN6693 crash)."""
    arr = np.stack(lines(left_cat=1, right_cat=2))
    objs = [car(1, 30.0, lane=0, vy=-8.0)]
    out = run(objs, props=arr)
    assert out.valid
    assert out.decision == "left", out.explain       # left dashed: allowed
    right_only = run(objs, props=np.stack(lines(left_cat=2, right_cat=2)))
    assert right_only.lane_target == 0, right_only.explain   # both solid: no change
    assert "solid line on the right" in right_only.explain
    empty = run([], props=np.zeros((0, 86)))
    assert empty.valid and empty.decision == "keep"


def test_following_at_normal_gap_is_keep_lane():
    """Same-speed lead at ~2 s: neither 'slow down' nor an overtake (GRMN6693)."""
    v = 17.4
    objs = [car(1, 35.0, lane=0, vy=0.0)]
    out = run(objs, v=v, props=lines())
    assert out.decision == "keep", out.explain
    assert abs(out.accel) < 0.6, out.explain
    assert "own lane not slowing us" in out.explain


def test_range_glitch_is_not_a_brake():
    """One frame of 'closing 17 m/s' from a range jump must not trigger Brake (GRMN6695)."""
    p = BehaviorPlanner()
    w = world(seen_left=False, seen_right=False)
    v = 15.0
    for _ in range(15):
        p.update(w, [car(1, 14.0, lane=0, vy=-0.5)], v, DT, proposals=lines())
    out = p.update(w, [car(1, 13.0, lane=0, vy=-17.0)], v, DT, proposals=lines())
    assert out.decision != "brake", out.explain


def test_real_hard_braking_still_warns():
    p = BehaviorPlanner()
    w = world(seen_left=False, seen_right=False)
    out = None
    z, vy = 30.0, 0.0
    for _ in range(25):            # lead brakes at 8 m/s^2 from our speed
        vy -= 8.0 * DT
        z += vy * DT
        out = p.update(w, [car(1, max(z, 1.0), lane=0, vy=vy)], 20.0, DT, proposals=lines())
    assert out.decision == "brake", out.explain


def test_new_track_is_not_assumed_closing_at_ego_speed():
    """A new car ahead starts 'stationary' in the tracker; that is not a Brake (GRMN6695)."""
    p = BehaviorPlanner()
    w = world(seen_left=False, seen_right=False)
    v = 15.0
    for _ in range(10):
        p.update(w, [], v, DT, proposals=lines())
    seen = []
    for vy in (-14.7, -9.0, -4.0, -2.2, -2.2, -2.0):
        seen.append(p.update(w, [car(7, 12.0, lane=0, vy=vy)], v, DT, proposals=lines()).decision)
    assert "brake" not in seen, seen


def test_parked_truck_beside_is_not_a_cut_in():
    """A parked truck at the right edge whose x wobbles toward us (GRMN6695 f185)."""
    p = BehaviorPlanner()
    w = world(seen_left=False, seen_right=True)
    v = 15.6
    out = None
    z = 25.0
    for _ in range(30):
        z -= v * DT
        out = p.update(w, [car(100, max(z, 6.0), lane=1, x=5.4, vx=-1.8, vy=-v - 1.9,
                               label="truck")], v, DT, proposals=lines())
    assert out.decision != "brake", out.explain
