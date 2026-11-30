"""Every tunable of the trajectory planner, in one place.

Change values here, nowhere else. Units are SI (m, s, m/s, m/s^2).

Frame (same as ``LaneWorld`` and ``CIPOTracker``): ego at the origin,
x lateral (+ right), y forward along the ego heading, ground plane.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TemplateConfig:
    """How the template bank is built (LSS "Shoot": sample, then K-means)."""

    horizon_s: float = 3.0          # how far ahead each template looks
    steps: int = 12                 # points per template (dt = horizon / steps)
    k: int = 48                     # templates per speed bin, after K-means
    samples_per_bin: int = 900      # raw trajectories sampled before clustering
    kmeans_iters: int = 18
    seed: int = 7

    # Templates are built per ego-speed bin, then picked by the current speed.
    speed_bin_mps: float = 2.5
    speed_max_mps: float = 40.0

    # Raw-sample distribution.
    lane_width_m: float = 3.7
    p_keep: float = 0.42            # stay in lane (small drift)
    p_change: float = 0.40          # one lane left or right (split evenly)
    p_double: float = 0.06          # two lanes
    # The rest are free lateral nudges inside +-1.6 m.
    keep_sigma_m: float = 0.25
    change_sigma_m: float = 0.35
    lat_time_s: tuple = (2.0, 5.5)  # time to complete the lateral move
    max_lat_acc: float = 2.5        # caps how fast a lateral move may be
    acc_sigma: float = 1.3          # longitudinal acceleration spread
    acc_range: tuple = (-6.0, 2.0)  # hard brake .. gentle acceleration


@dataclass(frozen=True)
class CostConfig:
    """Weights of the hand-built cost map. Bigger = more avoided."""

    # Ego footprint around each template point (the point is the car centre).
    ego_half_width_m: float = 0.95
    ego_half_length_m: float = 2.4

    # Road: leaving the known drivable lanes. Close to a collision on purpose:
    # with unknown lanes the planner should brake, not swerve onto the shoulder.
    w_offroad: float = 20.0
    edge_soft_m: float = 0.5        # soft ramp inside the road edge
    # Straddling an interior lane line (prefers lane centres).
    w_line: float = 0.35
    line_sigma_m: float = 0.45
    # Being in another lane than the ego lane at all (a lane change has a cost).
    w_other_lane: float = 0.12

    # Objects, predicted forward with constant velocity.
    w_collision: float = 25.0       # footprints overlap
    w_proximity: float = 4.0        # soft halo around each vehicle
    lat_margin_m: float = 0.6       # halo width, sideways
    lon_margin_m: float = 3.0       # halo length at standstill
    lon_margin_per_mps: float = 0.45  # halo grows with ego speed (time-gap feel)
    sigma_growth_per_s: float = 0.25  # prediction gets less certain with time
    max_object_range_m: float = 90.0

    # Template-level terms (comfort and progress).
    w_progress: float = 1.2         # slowing down without a reason
    w_brake: float = 0.08           # per m/s^2 of deceleration
    w_lateral: float = 0.05         # per m of total lateral move
    w_consistency: float = 0.25     # per m of difference from last frame's choice

    # Near points matter more than far ones (prediction is better near).
    time_discount: float = 0.35     # weight(t) = 1 / (1 + time_discount * t)


@dataclass(frozen=True)
class DecisionConfig:
    """Turning the cheapest template into a label and a colour."""

    safe_cost: float = 0.9          # template is "safe" below this
    caution_cost: float = 2.5       # above this the chosen plan is a warning
    switch_margin: float = 0.12     # new best must beat the held one by this
    slow_acc: float = -1.2          # chosen accel below this reads "slow down"
    brake_acc: float = -3.5         # ... and below this reads "brake"
    path_ema: float = 0.55          # display smoothing of the chosen path (1 = none)
    min_speed_mps: float = 1.0      # below this the planner idles (car stopped)


@dataclass(frozen=True)
class PlannerConfig:
    templates: TemplateConfig = TemplateConfig()
    cost: CostConfig = CostConfig()
    decision: DecisionConfig = DecisionConfig()
    max_alternatives: int = 6       # extra safe templates handed to the display


DEFAULT_CONFIG = PlannerConfig()
