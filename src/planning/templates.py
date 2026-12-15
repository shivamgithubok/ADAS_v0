"""Trajectory template bank: many sampled ego paths, clustered with K-means.

This is the "Shoot" step of Lift-Splat-Shoot (Philion and Fidler, 2020): the
planner does not invent a path every frame, it picks the cheapest one from a
fixed set of K templates. The templates come from clustering a large set of
plausible ego trajectories, so they cover keep-lane, lane changes, nudges,
gentle acceleration and braking at the right proportions.

LSS clusters recorded expert trajectories. Here they are sampled from a simple
kinematic model instead, so the bank needs no dataset. ``TemplateBank`` can be
swapped for one loaded from recorded drives later (``TemplateBank.from_arrays``)
without changing the planner.

Templates are expressed on a straight road. The planner bends them along the
lane shape at run time, so one bank works on curves too.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from src.planning.config import TemplateConfig


@dataclass(frozen=True)
class TemplateSet:
    """K templates for one ego-speed bin.

    xy:   (K, N, 2) positions of the car centre, metres, straight-road frame
    t:    (N,) time of each point, s
    acc:  (K,) longitudinal acceleration of each template, m/s^2
    lat:  (K,) lateral offset reached at the horizon, m
    size: (K,) how many raw samples fell in each cluster (how common it is)
    speed_mps: ego speed this set was built for
    """

    xy: np.ndarray
    t: np.ndarray
    acc: np.ndarray
    lat: np.ndarray
    size: np.ndarray
    speed_mps: float

    @property
    def k(self) -> int:
        return int(self.xy.shape[0])


def _smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def sample_trajectories(speed_mps: float, n: int, cfg: TemplateConfig,
                        rng: np.random.Generator):
    """n raw trajectories around ``speed_mps``. Returns (xy, t, acc, lat)."""
    steps = int(cfg.steps)
    t = np.linspace(cfg.horizon_s / steps, cfg.horizon_s, steps)
    w = float(cfg.lane_width_m)

    # Lateral target: keep lane, one lane change, two lanes, or a free nudge.
    kind = rng.random(n)
    sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    lat = rng.uniform(-1.6, 1.6, n)
    keep = kind < cfg.p_keep
    change = (kind >= cfg.p_keep) & (kind < cfg.p_keep + cfg.p_change)
    double = (kind >= cfg.p_keep + cfg.p_change) & (
        kind < cfg.p_keep + cfg.p_change + cfg.p_double)
    lat[keep] = rng.normal(0.0, cfg.keep_sigma_m, int(keep.sum()))
    lat[change] = sign[change] * (w + rng.normal(0.0, cfg.change_sigma_m, int(change.sum())))
    lat[double] = sign[double] * (2 * w + rng.normal(0.0, cfg.change_sigma_m, int(double.sum())))

    # Time to finish the lateral move, never faster than max lateral accel
    # (smoothstep peak acceleration is 6 d / tau^2).
    tau = rng.uniform(cfg.lat_time_s[0], cfg.lat_time_s[1], n)
    tau = np.maximum(tau, np.sqrt(6.0 * np.abs(lat) / max(cfg.max_lat_acc, 1e-3)))
    x = lat[:, None] * _smoothstep(t[None, :] / tau[:, None])

    # Longitudinal: constant acceleration, the car never reverses.
    v0 = np.maximum(0.0, speed_mps + rng.uniform(-0.5, 0.5, n) * cfg.speed_bin_mps)
    acc = np.clip(rng.normal(0.0, cfg.acc_sigma, n), cfg.acc_range[0], cfg.acc_range[1])
    # Strong braking is rarer than gentle speed changes, but must exist.
    brake = rng.random(n) < 0.12
    acc[brake] = rng.uniform(cfg.acc_range[0], -2.5, int(brake.sum()))
    t_stop = np.where(acc < 0, v0 / np.maximum(-acc, 1e-6), np.inf)
    tt = np.minimum(t[None, :], t_stop[:, None])
    y = v0[:, None] * tt + 0.5 * acc[:, None] * tt ** 2

    xy = np.stack([x, y], axis=-1)
    return xy, t, acc, lat


def kmeans(data: np.ndarray, k: int, iters: int, rng: np.random.Generator):
    """Plain K-means with k-means++ seeding. data: (M, D). Returns (centres, labels)."""
    m = data.shape[0]
    k = int(min(k, m))
    centres = np.empty((k, data.shape[1]), dtype=np.float64)
    centres[0] = data[rng.integers(m)]
    d2 = np.sum((data - centres[0]) ** 2, axis=1)
    for j in range(1, k):
        total = float(d2.sum())
        idx = rng.integers(m) if total <= 0 else rng.choice(m, p=d2 / total)
        centres[j] = data[idx]
        d2 = np.minimum(d2, np.sum((data - centres[j]) ** 2, axis=1))

    labels = np.zeros(m, dtype=np.int64)
    sq = np.sum(data ** 2, axis=1)
    for _ in range(int(iters)):
        dist = sq[:, None] - 2.0 * data @ centres.T + np.sum(centres ** 2, axis=1)[None, :]
        new = np.argmin(dist, axis=1)
        if np.array_equal(new, labels) and _ > 0:
            break
        labels = new
        for j in range(k):
            members = labels == j
            if members.any():
                centres[j] = data[members].mean(axis=0)
            else:  # empty cluster: re-seed on the worst-fit point
                far = int(np.argmax(dist[np.arange(m), labels]))
                centres[j] = data[far]
    return centres, labels


def build_template_set(speed_mps: float, cfg: TemplateConfig,
                       rng: Optional[np.random.Generator] = None) -> TemplateSet:
    rng = rng if rng is not None else np.random.default_rng(cfg.seed)
    xy, t, acc, lat = sample_trajectories(speed_mps, cfg.samples_per_bin, cfg, rng)
    n, steps, _ = xy.shape
    # Cluster on positions; lateral is scaled up so lane changes are not
    # merged into straight paths just because forward distance dominates.
    feats = xy.copy()
    feats[..., 0] *= 2.0
    centres, labels = kmeans(feats.reshape(n, -1), cfg.k, cfg.kmeans_iters, rng)
    k = centres.shape[0]
    cxy = centres.reshape(k, steps, 2).copy()
    cxy[..., 0] /= 2.0
    size = np.bincount(labels, minlength=k)
    c_acc = np.array([acc[labels == j].mean() if size[j] else 0.0 for j in range(k)])
    c_lat = cxy[:, -1, 0].copy()
    keep = size > 0
    return TemplateSet(
        xy=cxy[keep], t=t, acc=c_acc[keep], lat=c_lat[keep], size=size[keep],
        speed_mps=float(speed_mps),
    )


class TemplateBank:
    """Template sets per ego-speed bin, built lazily the first time a bin is used."""

    def __init__(self, cfg: TemplateConfig = TemplateConfig()):
        self.cfg = cfg
        self._sets: Dict[int, TemplateSet] = {}
        self._lock = threading.Lock()

    def bin_of(self, speed_mps: float) -> int:
        v = float(np.clip(speed_mps or 0.0, 0.0, self.cfg.speed_max_mps))
        return int(round(v / self.cfg.speed_bin_mps))

    def get(self, speed_mps: float) -> TemplateSet:
        b = self.bin_of(speed_mps)
        ts = self._sets.get(b)
        if ts is None:
            # Build without holding the lock. Waiting on it starved the frame:
            # the warm-up thread re-takes it bin after bin, and a frame that
            # needed one bin waited ~3 s for the whole bank. Same seed per bin,
            # so a rare duplicate build gives the identical set.
            rng = np.random.default_rng(self.cfg.seed + 1000 * b)
            built = build_template_set(b * self.cfg.speed_bin_mps, self.cfg, rng)
            with self._lock:
                ts = self._sets.setdefault(b, built)
        return ts

    def warm_up(self) -> None:
        """Build every bin now (a few seconds on a Jetson CPU) instead of on demand."""
        n = int(round(self.cfg.speed_max_mps / self.cfg.speed_bin_mps))
        for b in range(n + 1):
            if b not in self._sets:
                self.get(b * self.cfg.speed_bin_mps)

    def warm_up_async(self) -> Optional[threading.Thread]:
        """Build every bin in one background thread so no frame waits for K-means.

        Started at most once per bank; later calls return the running thread.
        """
        with self._lock:
            th = getattr(self, "_warm_thread", None)
            if th is None:
                th = threading.Thread(target=self.warm_up, name="template-warmup", daemon=True)
                self._warm_thread = th
                th.start()
        return th

    _shared: Dict[TemplateConfig, "TemplateBank"] = {}
    _shared_lock = threading.Lock()

    @classmethod
    def shared(cls, cfg: TemplateConfig = TemplateConfig()) -> "TemplateBank":
        """One bank per configuration per process (templates are deterministic)."""
        with cls._shared_lock:
            bank = cls._shared.get(cfg)
            if bank is None:
                bank = cls._shared[cfg] = cls(cfg)
            return bank

    @classmethod
    def from_arrays(cls, sets: Dict[int, TemplateSet],
                    cfg: TemplateConfig = TemplateConfig()) -> "TemplateBank":
        """Use templates clustered elsewhere (for example from recorded drives)."""
        bank = cls(cfg)
        bank._sets = dict(sets)
        return bank
