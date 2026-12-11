"""Behaviour planner: IDM for following and braking, MOBIL for lane changes, Frenet path.

    tracked objects --TrackFilter--> trusted objects
    LaneWorld + lane proposals --LineTypeVoter--> left/right line type
    per lane (ego, left, right): lead vehicle, side clearance, IDM acceleration
    MOBIL: is a neighbour lane clearly better and safe?  -> LaneChangeAdvisor
    IDM in the chosen lane                              -> keep / slow / brake
    Frenet quintic to the chosen lane centre            -> path drawn by the cluster

Every number has a physical meaning (m, s, m/s^2), and ``PlanResult.explain``
says in one line why the decision was made. Output is the same ``PlanResult``
as the template planner, so the HUD, camera band and 3D scene need no change.

Advisory only (SAE Level 0). The rear of the neighbour lanes is not visible to
a front camera, so lane-change suggestions never claim the rear is clear.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.planning.config import DEFAULT_CONFIG, PlannerConfig
from src.planning.cost_map import RoadModel
from src.planning.frenet import frenet_path, lateral_duration
from src.planning.idm import idm_accel, time_to_collision
from src.planning.line_types import LineTypeVoter
from src.planning.mobil import LaneChangeAdvisor, LaneOption, evaluate
from src.planning.planner import (
    LEVEL_CAUTION, LEVEL_SAFE, LEVEL_WARNING, PlanResult,
)
from src.planning.scene_context import SceneContext, SceneSource
from src.planning.track_filter import TrackFilter

LANE_OPEN_HOLD_S = 1.5
ADJ_OBJECT_RANGE_M = 60.0
# Longitudinal label hysteresis: enter at the config threshold, leave a bit above it.
LABEL_EXIT_MARGIN = 0.4


@dataclass
class _Lead:
    gap_m: float
    v_mps: float              # over the ground
    closing_mps: float
    track_id: int


class BehaviorPlanner:
    def __init__(self, cfg: PlannerConfig = DEFAULT_CONFIG,
                 scene: Optional[SceneSource] = None):
        self.cfg = cfg
        self.scene = scene or SceneSource()
        self.tracks = TrackFilter(cfg.behavior.tracks)
        self.lines = LineTypeVoter(alpha=cfg.behavior.line_vote_alpha)
        self.advisor = LaneChangeAdvisor(cfg.behavior.mobil)
        self.reset()

    def reset(self) -> None:
        self.tracks.reset()
        self.lines.reset()
        self.advisor.reset()
        self._open_age = {-1: 1e9, 1: 1e9}
        self._lane_changes = None
        self._long_label = "keep"
        self.last = PlanResult(reason="starting", planner="behavior")

    # ------------------------------------------------------------- geometry
    def _road(self, world, objects, dt) -> RoadModel:
        for side, slot in ((-1, -2), (1, 2)):
            seen = bool(world is not None and getattr(world, "valid", False)
                        and world.is_seen(slot))
            if not seen:
                for o in objects:
                    li = o.get("lane_index")
                    if li is not None and int(li) == side and \
                            0.0 < float(o.get("Z_3d", 0.0)) < ADJ_OBJECT_RANGE_M:
                        seen = True
                        break
            self._open_age[side] = 0.0 if seen else self._open_age[side] + dt
        return RoadModel.from_lane_world(
            world, self._open_age[-1] <= LANE_OPEN_HOLD_S, self._open_age[1] <= LANE_OPEN_HOLD_S)

    def _center_fn(self, road: RoadModel, lane: int):
        w = self.cfg.behavior.lane_width_m
        if not road.valid:
            return lambda y: np.zeros_like(np.asarray(y, dtype=np.float64)) + lane * w
        pairs = {0: (-1, 1), -1: (-2, -1), 1: (1, 2)}
        a, b = pairs[lane]
        return lambda y: 0.5 * (road.boundary(a, y) + road.boundary(b, y))

    def _lane_of(self, road: RoadModel, o: dict) -> Optional[int]:
        x, z = float(o["X_3d"]), float(o["Z_3d"])
        if road.valid:
            return road.lane_index(x, z)
        li = o.get("lane_index")
        if li is not None and int(li) != 99:
            return int(li)
        return int(round(x / self.cfg.behavior.lane_width_m))

    # --------------------------------------------------------------- update
    def update(self, lane_world, objects: Sequence[dict], speed_mps: Optional[float],
               dt: float = 1.0 / 15.0, scene: Optional[SceneContext] = None,
               proposals=None) -> PlanResult:
        t0 = time.perf_counter()
        bc = self.cfg.behavior
        dt = float(np.clip(dt or 1.0 / 15.0, 1e-3, 0.5))
        ctx = scene or self.scene.get()
        margin = float(ctx.margin_scale)

        if speed_mps is None:
            return self._idle("no speed", ctx, t0)
        v = max(0.0, float(speed_mps))
        if v < self.cfg.decision.min_speed_mps:
            return self._idle("stopped", ctx, t0)

        objs = self.tracks.update(objects, dt)
        road = self._road(lane_world, objs, dt)
        line = self.lines.update(lane_world if road.valid else None, proposals)

        # Ego lane change by the driver (the lane world relabels its slots).
        changed = False
        if lane_world is not None and getattr(lane_world, "valid", False):
            n = int(getattr(lane_world, "lane_changes", 0))
            changed = self._lane_changes is not None and n != self._lane_changes
            self._lane_changes = n

        # Per lane: nearest lead ahead and whether the side is occupied.
        leads: Dict[int, Optional[_Lead]] = {-1: None, 0: None, 1: None}
        blocked = {-1: False, 1: False}
        side_clear = bc.mobil.side_clear_m * margin
        for o in objs:
            lane = self._lane_of(road, o)
            z = float(o["Z_3d"])
            gap = z - bc.front_offset_m
            v_obj = v + float(o.get("vy", 0.0))
            cands = [lane] if lane in leads else []
            # Cut-in: an adjacent car predicted inside our lane soon is our lead too.
            if (lane in (-1, 1) and abs(float(o.get("vx", 0.0))) > 0.0
                    and v_obj >= bc.cut_in_min_ground_mps):
                xp = float(o["X_3d"]) + float(o["vx"]) * bc.cut_in_horizon_s
                if road.valid:
                    lo, hi = float(road.boundary(-1, z)), float(road.boundary(1, z))
                else:
                    lo, hi = -bc.lane_width_m / 2, bc.lane_width_m / 2
                if lo - 0.9 < xp < hi + 0.9:
                    cands.append(0)
            for L in cands:
                cur = leads[L]
                if cur is None or gap < cur.gap_m:
                    leads[L] = _Lead(gap, v_obj, v - v_obj, int(o.get("track_id", -1)))
            if lane in blocked and gap < side_clear:
                blocked[lane] = True

        v0 = max(bc.idm.desired_speed_min_mps, v * bc.idm.desired_speed_factor)

        def accel_in(L: int) -> float:
            ld = leads[L]
            if ld is None:
                return idm_accel(v, v0, None, None, bc.idm, margin)
            return idm_accel(v, v0, ld.gap_m, ld.v_mps, bc.idm, margin)

        a_cur = accel_in(0)
        lead0 = leads[0]
        ttc0 = math.inf if lead0 is None else time_to_collision(lead0.gap_m, lead0.closing_mps)
        # Emergency in our lane: the display says brake, it does not offer a lane change.
        emergency = (a_cur <= self.cfg.decision.brake_acc or ttc0 < bc.ttc_warning_s)
        ok, gain, why = {}, {}, {}
        mcfg = bc.mobil
        for side in (-1, 1):
            exists = road.left_open if side < 0 else road.right_open
            ld = leads[side]
            opt = LaneOption(
                side=side, exists=bool(road.valid and exists),
                crossable=LineTypeVoter.crossable(line[side], mcfg.allow_unknown_lines),
                line=line[side], accel=accel_in(side),
                lead_gap_m=None if ld is None else ld.gap_m,
                lead_thw_s=None if ld is None else ld.gap_m / max(v, 0.5),
                side_blocked=blocked[side],
            )
            ok[side], gain[side], why[side] = evaluate(opt, a_cur, mcfg)
            if emergency:
                ok[side], why[side] = False, "braking first"
        side = self.advisor.update(ok, gain, dt, ego_lane_changed=changed)
        if emergency and side:
            self.advisor.reset()
            side = 0

        target = side if side else 0
        a_cmd = min(a_cur, accel_in(target)) if target else a_cur
        lead = leads[target] if target else leads[0]

        level, ttc, thw = self._level(a_cmd, lead, v)
        decision, text = self._label(target, a_cmd, level)

        def path_to(L: int, a: float) -> np.ndarray:
            centre = self._center_fn(road, L)
            d0 = float(centre(np.array([0.0]))[0])
            lat_t = lateral_duration(d0, v, bc.lane_change_time_s,
                                     bc.min_lane_change_time_s, bc.max_lat_acc)
            return frenet_path(centre, v, a, bc.horizon_s, bc.path_steps, lat_t)

        # Draw the path at the commanded speed change, but never as speeding up:
        # the display does not advise accelerating.
        path = path_to(target, min(a_cmd, 0.0))
        # Other drivable options, for debug views: keep lane plus any safe side.
        options = [0] + [s for s in (-1, 1) if ok[s]]
        alt_paths, alt_cost = [], []
        all_paths, all_cost = [], []
        for L in sorted(set(options + [target])):
            a_L = a_cur if L == 0 else min(a_cur, accel_in(L))
            p = path if L == target else path_to(L, min(a_L, 0.0))
            all_paths.append(p[:, :2])
            all_cost.append(max(0.0, -a_L))
            if L != target:
                alt_paths.append(p[:, :2])
                alt_cost.append(max(0.0, -a_L))

        explain = self._explain(leads[0], ttc, thw, why, side, a_cmd)
        n_lanes = 1 + int(road.valid and road.left_open) + int(road.valid and road.right_open)
        n_safe = int(level < LEVEL_WARNING) + sum(1 for s in (-1, 1) if ok[s])

        res = PlanResult(
            valid=True, path=path, cost=max(0.0, -a_cmd), level=level,
            decision=decision, text=text, lane_target=target, accel=a_cmd,
            n_safe=n_safe, n_total=n_lanes,
            alternatives=alt_paths[: self.cfg.max_alternatives], alt_costs=alt_cost,
            scene_label=ctx.label, speed_bin_mps=v,
            all_xy=np.stack(all_paths), all_cost=np.asarray(all_cost),
            terms={"a_current": np.array([a_cur]), "a_chosen": np.array([a_cmd]),
                   "gain_left": np.array([gain[-1]]), "gain_right": np.array([gain[1]])},
            explain=explain, planner="behavior",
        )
        if not road.valid:
            res.reason = "no lanes: ego lane assumed straight"
        res.compute_ms = (time.perf_counter() - t0) * 1000.0
        self.last = res
        return res

    # --------------------------------------------------------------- helpers
    def _level(self, a_cmd: float, lead: Optional[_Lead], v: float):
        bc, dc = self.cfg.behavior, self.cfg.decision
        ttc = math.inf if lead is None else time_to_collision(lead.gap_m, lead.closing_mps)
        thw = math.inf if lead is None or v < 2.0 else lead.gap_m / v
        if a_cmd <= dc.brake_acc or ttc < bc.ttc_warning_s:
            return LEVEL_WARNING, ttc, thw
        if a_cmd <= dc.slow_acc or ttc < bc.ttc_caution_s or thw < bc.thw_caution_s:
            return LEVEL_CAUTION, ttc, thw
        return LEVEL_SAFE, ttc, thw

    def _label(self, target: int, a_cmd: float, level: int):
        dc = self.cfg.decision
        if target < 0:
            return "left", "Change left"
        if target > 0:
            return "right", "Change right"
        # Hysteresis on the longitudinal label: enter at the threshold, leave
        # only once the acceleration is clearly back above it.
        cur = self._long_label
        if level >= LEVEL_WARNING or a_cmd <= dc.brake_acc:
            new = "brake"
        elif a_cmd <= dc.slow_acc:
            new = "slow"
        elif cur == "brake" and a_cmd <= dc.brake_acc + LABEL_EXIT_MARGIN:
            new = "brake"
        elif cur in ("brake", "slow") and a_cmd <= dc.slow_acc + LABEL_EXIT_MARGIN:
            new = "slow"
        else:
            new = "keep"
        self._long_label = new
        return new, {"brake": "Brake", "slow": "Slow down", "keep": "Keep lane"}[new]

    @staticmethod
    def _explain(lead, ttc, thw, why, side, a_cmd) -> str:
        parts = []
        if lead is None:
            parts.append("lane ahead clear")
        else:
            s = f"lead {lead.gap_m:.0f} m"
            if lead.closing_mps > 0.3:
                s += f" closing {lead.closing_mps:.1f} m/s"
            if math.isfinite(ttc):
                s += f", TTC {ttc:.1f} s"
            parts.append(s)
        parts.append(f"IDM {a_cmd:+.1f} m/s²")
        if side:
            parts.append(why[side] + " · check mirror")
        else:
            parts.append("L: " + why[-1])
            parts.append("R: " + why[1])
        return " · ".join(parts)

    def _idle(self, reason: str, ctx: SceneContext, t0: float) -> PlanResult:
        self.advisor.reset()
        self._long_label = "keep"
        res = PlanResult(valid=False, reason=reason, scene_label=ctx.label,
                         planner="behavior",
                         compute_ms=(time.perf_counter() - t0) * 1000.0)
        self.last = res
        return res
