"""Template trajectory planner: score K templates on the cost map, pick the cheapest.

    LaneWorld + tracked objects + ego speed + scene context
        -> RoadModel + Obstacles -> CostMap
        -> TemplateBank.get(speed)  (K-means templates for this speed)
        -> bend templates along the lane shape, score every point
        -> + comfort / progress / consistency terms
        -> cheapest template = planned path; cheap ones = safe driving area

The output is advisory. The cluster is SAE Level 0: the plan is drawn for the
driver and never steers or brakes. Thresholds live in ``config.py``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from src.planning.config import DEFAULT_CONFIG, PlannerConfig
from src.planning.cost_map import CostMap, RoadModel, obstacles_from_objects
from src.planning.scene_context import SceneContext, SceneSource
from src.planning.templates import TemplateBank

LEVEL_NONE, LEVEL_SAFE, LEVEL_CAUTION, LEVEL_WARNING = 0, 1, 2, 3

# An adjacent lane counts as open this long after its evidence was last seen.
LANE_OPEN_HOLD_S = 1.5
ADJ_OBJECT_RANGE_M = 60.0


@dataclass
class PlanResult:
    valid: bool = False
    reason: str = ""                 # why the plan is invalid, when it is
    path: Optional[np.ndarray] = None    # (N, 3) x, y, t of the chosen path
    cost: float = 0.0
    level: int = LEVEL_NONE          # 1 safe, 2 caution, 3 warning
    decision: str = "none"           # keep | left | right | slow | brake | none
    text: str = ""
    lane_target: int = 0             # lane the path ends in: -1 left, 0 ego, +1 right
    accel: float = 0.0               # chosen template acceleration, m/s^2
    n_safe: int = 0
    n_total: int = 0
    alternatives: List[np.ndarray] = field(default_factory=list)   # (N, 2) each
    alt_costs: List[float] = field(default_factory=list)
    scene_label: str = "clear"
    speed_bin_mps: float = 0.0
    compute_ms: float = 0.0
    # Every template this frame (world frame) and its cost, for debug views.
    all_xy: Optional[np.ndarray] = None
    all_cost: Optional[np.ndarray] = None
    # Per-template cost terms (each (K,)), so a decision can be explained:
    # road, objects, progress, brake, lateral, consistency. They sum to all_cost.
    terms: Optional[dict] = None
    best_index: int = -1
    # One line saying why, e.g. "lead 24 m closing 6 m/s · left: dashed, +1.4 m/s²".
    explain: str = ""
    planner: str = "templates"

    def summary(self) -> dict:
        return {
            "valid": self.valid, "reason": self.reason, "decision": self.decision,
            "text": self.text, "level": self.level, "cost": round(float(self.cost), 3),
            "n_safe": self.n_safe, "n_total": self.n_total,
            "accel": round(float(self.accel), 2), "lane_target": self.lane_target,
            "scene": self.scene_label, "ms": round(self.compute_ms, 2),
            "planner": self.planner, "explain": self.explain,
        }


class TrajectoryPlanner:
    def __init__(self, cfg: PlannerConfig = DEFAULT_CONFIG,
                 scene: Optional[SceneSource] = None,
                 bank: Optional[TemplateBank] = None):
        self.cfg = cfg
        self.scene = scene or SceneSource()
        self.bank = bank or TemplateBank.shared(cfg.templates)
        if bank is None and cfg.prebuild_templates:
            self.bank.warm_up_async()
        self.reset()

    def reset(self) -> None:
        self._prev_y: Optional[np.ndarray] = None
        self._prev_x: Optional[np.ndarray] = None    # straight-road frame
        self._prev_idx = -1
        self._prev_bin = -1
        self._disp: Optional[np.ndarray] = None
        self._open_age = {-1: 1e9, 1: 1e9}
        self._shown = None          # (decision, text) on display
        self._pending = None
        self._pending_n = 0
        self.last = PlanResult(reason="starting")

    # --------------------------------------------------------------- lanes
    def _lane_open(self, world, objects, dt: float):
        """Is the adjacent lane on each side drivable?

        Yes when its outer line is tracked, or a vehicle is driving in it.
        Held for a moment so one missed frame does not close the lane.
        """
        for side, slot in ((-1, -2), (1, 2)):
            seen = bool(world is not None and getattr(world, "valid", False)
                        and world.is_seen(slot))
            if not seen:
                for o in objects or []:
                    li = o.get("lane_index")
                    if li is not None and int(li) == side and \
                            0.0 < float(o.get("Z_3d", 0.0)) < ADJ_OBJECT_RANGE_M:
                        seen = True
                        break
            self._open_age[side] = 0.0 if seen else self._open_age[side] + dt
        return (self._open_age[-1] <= LANE_OPEN_HOLD_S,
                self._open_age[1] <= LANE_OPEN_HOLD_S)

    # -------------------------------------------------------------- update
    def update(self, lane_world, objects: Sequence[dict], speed_mps: Optional[float],
               dt: float = 1.0 / 15.0, scene: Optional[SceneContext] = None,
               proposals=None) -> PlanResult:
        """``proposals`` is accepted for interface parity with BehaviorPlanner; unused."""
        t0 = time.perf_counter()
        cfg, dcfg = self.cfg, self.cfg.decision
        dt = float(np.clip(dt or 1.0 / 15.0, 1e-3, 0.5))
        ctx = scene or self.scene.get()

        if speed_mps is None:
            return self._idle("no speed", ctx, t0)
        v = max(0.0, float(speed_mps))
        if v < dcfg.min_speed_mps:
            return self._idle("stopped", ctx, t0)

        left_open, right_open = self._lane_open(lane_world, objects, dt)
        road = RoadModel.from_lane_world(lane_world, left_open, right_open)
        obstacles = obstacles_from_objects(objects, v, cfg.cost.max_object_range_m)
        cmap = CostMap(road, obstacles, v, ctx, cfg.cost)

        b = self.bank.bin_of(v)
        ts = self.bank.get(v)
        tx, ty = ts.xy[..., 0], ts.xy[..., 1]          # (K, N) straight-road frame
        t = np.broadcast_to(ts.t[None, :], tx.shape)
        wx = tx + road.shape(ty)                       # bent along the lane

        w = 1.0 / (1.0 + cfg.cost.time_discount * ts.t)
        wmean = lambda a: (a * w[None, :]).sum(axis=1) / w.sum()
        road_term = wmean(cmap.road_cost(wx, ty))
        obj_term = wmean(cmap.object_cost(wx, ty, t))

        c = cfg.cost
        horizon = ts.t[-1]
        y_keep = v * horizon
        progress = np.maximum(0.0, y_keep - ty[:, -1]) / max(y_keep, 1.0)
        terms = {
            "road": road_term,
            "objects": obj_term,
            "progress": c.w_progress * progress,
            "brake": c.w_brake * np.maximum(0.0, -ts.acc),
            "lateral": c.w_lateral * np.abs(ts.lat),
            "consistency": np.zeros_like(road_term),
        }
        # Temporal consistency: stay close to last frame's choice, shifted by
        # the distance the car has driven since.
        if self._prev_y is not None:
            ds = v * dt
            prev = np.interp(ty + ds, self._prev_y, self._prev_x,
                             left=self._prev_x[0], right=self._prev_x[-1])
            diff = np.mean(np.abs(tx - prev), axis=1)
            terms["consistency"] = c.w_consistency * np.minimum(diff, c.consistency_cap_m)
        total = sum(terms.values())

        best = int(np.argmin(total))
        if (b == self._prev_bin and 0 <= self._prev_idx < len(total)
                and total[self._prev_idx] < total[best] + dcfg.switch_margin):
            best = self._prev_idx

        self._prev_idx, self._prev_bin = best, b
        self._prev_y = ty[best].copy()
        self._prev_x = tx[best].copy()

        # Display path, eased so it does not twitch between frames.
        path_x = wx[best]
        if self._disp is not None and self._disp.shape == path_x.shape:
            a = float(dcfg.path_ema)
            path_x = a * path_x + (1.0 - a) * self._disp
        self._disp = path_x.copy()
        path = np.stack([path_x, ty[best], ts.t], axis=1)

        cost = float(total[best])
        level = (LEVEL_SAFE if cost < dcfg.safe_cost
                 else LEVEL_CAUTION if cost < dcfg.caution_cost else LEVEL_WARNING)
        acc = float(ts.acc[best])
        lane_target = int(np.clip(road.lane_index(float(path_x[-1]), float(ty[best, -1])), -1, 1))
        decision, text = self._debounce(*self._decide(level, lane_target, acc), level)

        safe = np.flatnonzero(total < dcfg.safe_cost)
        alts, alt_costs = self._alternatives(total, wx, ty, best, safe)

        res = PlanResult(
            valid=True, path=path, cost=cost, level=level, decision=decision, text=text,
            lane_target=lane_target, accel=acc, n_safe=int(len(safe)), n_total=int(len(total)),
            alternatives=alts, alt_costs=alt_costs, scene_label=ctx.label,
            speed_bin_mps=float(ts.speed_mps),
            all_xy=np.stack([wx, ty], axis=-1), all_cost=total,
            terms=terms, best_index=best,
        )
        if not road.valid:
            res.reason = "no lanes: ego lane assumed straight"
        res.compute_ms = (time.perf_counter() - t0) * 1000.0
        self.last = res
        return res

    # ------------------------------------------------------------- helpers
    def _idle(self, reason: str, ctx: SceneContext, t0: float) -> PlanResult:
        self._prev_y = self._prev_x = self._disp = None
        self._prev_idx = -1
        self._shown = self._pending = None
        self._pending_n = 0
        res = PlanResult(valid=False, reason=reason, scene_label=ctx.label,
                         compute_ms=(time.perf_counter() - t0) * 1000.0)
        self.last = res
        return res

    def _decide(self, level: int, lane_target: int, acc: float):
        d = self.cfg.decision
        if level >= LEVEL_WARNING:
            return "brake", "No safe path · brake"
        if lane_target < 0:
            return "left", "Change left"
        if lane_target > 0:
            return "right", "Change right"
        if acc <= d.brake_acc:
            return "brake", "Brake"
        if acc <= d.slow_acc:
            return "slow", "Slow down"
        return "keep", "Keep lane"

    def _debounce(self, decision: str, text: str, level: int):
        """Show a new decision only once it has held for a few frames.

        Escalation to a warning is shown at once; everything else waits
        ``decision_hold_frames`` so a single noisy frame cannot flip the label.
        """
        cand = (decision, text)
        if self._shown is None or level >= LEVEL_WARNING or cand == self._shown:
            self._shown, self._pending, self._pending_n = cand, None, 0
            return cand
        if cand == self._pending:
            self._pending_n += 1
        else:
            self._pending, self._pending_n = cand, 1
        if self._pending_n >= int(self.cfg.decision.decision_hold_frames):
            self._shown, self._pending, self._pending_n = cand, None, 0
        return self._shown

    def _alternatives(self, total, wx, ty, best, safe):
        """A few distinct safe templates besides the chosen one."""
        out, costs, taken = [], [], [(round(float(wx[best, -1])), int(ty[best, -1] // 8))]
        for j in safe[np.argsort(total[safe])]:
            if j == best:
                continue
            key = (round(float(wx[j, -1])), int(ty[j, -1] // 8))
            if key in taken:
                continue
            taken.append(key)
            out.append(np.stack([wx[j], ty[j]], axis=1))
            costs.append(float(total[j]))
            if len(out) >= self.cfg.max_alternatives:
                break
        return out, costs
