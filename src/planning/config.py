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
    # Pull toward the centre of whichever drivable lane the point is in, per m^2.
    # Without it, a 1.5 m "nudge" costs the same as driving straight.
    w_center: float = 0.08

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
    # Tie-breaker toward last frame's choice. Capped on purpose: the plan is
    # advisory, so when the driver does not follow a lane change the old path
    # must not keep winning on consistency alone (it did, on GRMN6693).
    w_consistency: float = 0.15     # per m of difference from last frame's choice
    consistency_cap_m: float = 0.6  # differences beyond this add nothing more

    # Near points matter more than far ones (prediction is better near).
    time_discount: float = 0.35     # weight(t) = 1 / (1 + time_discount * t)


@dataclass(frozen=True)
class DecisionConfig:
    """Turning the cheapest template into a label and a colour."""

    safe_cost: float = 0.9          # template is "safe" below this
    caution_cost: float = 2.5       # above this the chosen plan is a warning
    # New best must beat the held template by this. Small: on an empty road all
    # costs are ~0.1, and a larger margin froze whichever template came first.
    # The label debounce below handles flicker.
    switch_margin: float = 0.04
    decision_hold_frames: int = 3   # a new label must persist this long to show
    slow_acc: float = -1.2          # chosen accel below this reads "slow down"
    brake_acc: float = -3.5         # ... and below this reads "brake"
    path_ema: float = 0.55          # display smoothing of the chosen path (1 = none)
    min_speed_mps: float = 1.0      # below this the planner idles (car stopped)


@dataclass(frozen=True)
class IDMConfig:
    """Intelligent Driver Model (Treiber, Hennecke, Helbing 2000)."""

    a_max: float = 1.5              # comfortable acceleration, m/s^2
    b_comf: float = 2.0             # comfortable deceleration, m/s^2
    time_headway_s: float = 1.5     # desired time gap to the lead
    min_gap_m: float = 2.5          # standstill gap
    delta: float = 4.0              # free-road acceleration exponent
    a_min: float = -8.0             # physical braking limit the output is clipped to
    # Desired speed when no limit is known: this factor times the current speed.
    # It must sit clearly above the current speed: with v0 = v + 1 m/s IDM wants
    # a ~64 m gap at 17 m/s and reads a normal 2 s gap as "slow down" (GRMN6693).
    # At 1.3 a lead at about a 2 s gap is in equilibrium (acceleration ~0).
    # The display never suggests speeding up, so a high v0 is harmless.
    desired_speed_factor: float = 1.3
    desired_speed_min_mps: float = 3.0
    # ACC variant (Kesting, Treiber, Helbing 2010): blend IDM with the
    # constant-acceleration heuristic so a large speed difference at a long gap
    # does not read as an emergency. 0 = plain IDM, 0.99 = the paper's value.
    coolness: float = 0.99


@dataclass(frozen=True)
class MOBILConfig:
    """Lane-change model MOBIL (Kesting, Treiber, Helbing 2007), front camera only."""

    gain_threshold: float = 0.4     # target lane must be this much better, m/s^2
    safe_decel: float = 2.0         # ego must not need to brake harder than this in the target lane
    min_lead_gap_s: float = 0.9     # time gap to the target-lane lead after the change
    # Only suggest a lane change when our own lane actually slows us down
    # (IDM below this). A free lane next to a same-speed lead is not a reason.
    min_impediment: float = -0.5
    side_clear_m: float = 9.0       # no vehicle in the target lane closer than this ahead
    # The rear of the target lane is not visible: suggestions say "check mirror".
    allow_unknown_lines: bool = True    # unknown line type counts as crossable
    suggest_hold_s: float = 0.5     # incentive must persist this long before showing
    min_show_s: float = 1.5         # once shown, keep the suggestion at least this long
    timeout_s: float = 6.0          # driver did not take it: withdraw ...
    cooldown_s: float = 4.0         # ... and do not suggest that side again for this long


@dataclass(frozen=True)
class TrackFilterConfig:
    """Input checks on tracked objects before they reach the behaviour planner."""

    min_frames: int = 2             # ignore a track seen fewer frames than this
    lateral_trust_frames: int = 8   # lateral speed is zero until a track is this old
    max_lateral_mps: float = 2.5    # clamp lateral speed (lane changes rarely exceed this)
    vel_ema: float = 0.4            # smoothing of both velocity components (1 = none)
    max_rel_accel: float = 10.0     # m/s^2: hard braking (~9) plus margin
    long_trust_frames: int = 4      # relative speed unknown for this many frames (~0.27 s)
    max_range_m: float = 90.0
    forget_s: float = 1.0           # drop a track's history after this long unseen


@dataclass(frozen=True)
class BehaviorConfig:
    idm: IDMConfig = IDMConfig()
    mobil: MOBILConfig = MOBILConfig()
    tracks: TrackFilterConfig = TrackFilterConfig()
    lane_width_m: float = 3.7       # used when no lane model is available
    front_offset_m: float = 1.0     # camera to front bumper; gaps are measured from the bumper
    horizon_s: float = 3.0          # length of the drawn path
    path_steps: int = 12
    lane_change_time_s: float = 4.0     # lateral move duration at highway speed
    min_lane_change_time_s: float = 2.5
    max_lat_acc: float = 1.5        # caps how fast the drawn lane change is
    cut_in_horizon_s: float = 1.5   # an adjacent car predicted in our lane within this is a lead
    # Only moving traffic cuts in. A parked vehicle's measured x wobbles with
    # perspective (GRMN6695: a parked truck "drifting" 1.8 m/s toward us).
    cut_in_min_ground_mps: float = 3.0
    # Level thresholds (match src/adas/threat.py: TTC 4.0 / 2.6 s, THW 1.0 s).
    ttc_caution_s: float = 4.0
    ttc_warning_s: float = 2.6
    thw_caution_s: float = 1.0
    line_vote_alpha: float = 0.25   # line-type vote smoothing per boundary


@dataclass(frozen=True)
class PlannerConfig:
    # Which planner make_planner() builds: "behavior" (IDM + MOBIL + Frenet)
    # or "templates" (LSS-style K-means templates on a cost map).
    # ADAS_PLANNER_KIND overrides it at run time.
    kind: str = "behavior"
    templates: TemplateConfig = TemplateConfig()
    cost: CostConfig = CostConfig()
    decision: DecisionConfig = DecisionConfig()
    behavior: BehaviorConfig = BehaviorConfig()
    max_alternatives: int = 6       # extra safe paths handed to the display
    # Template planner only: build every speed bin in a background thread at
    # start, instead of stalling a frame (50-90 ms) the first time a bin is used.
    prebuild_templates: bool = True


DEFAULT_CONFIG = PlannerConfig()
