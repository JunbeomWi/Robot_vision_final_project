"""Streaming position filters for the object pose (used live by ros2/pose_logger_node.py and
offline by evaluation/offline_filters.py, so both run exactly the same code).

Each filter is fed one valid sample at a time: update(t, p) with t in seconds and p = (x, y, z),
and returns the filtered position. hold() returns the last output (used while the tag is lost).

reset_gap_s: if more than this many seconds passed since the previous valid sample, the filter
restarts from the new measurement instead of blending it with the stale pre-occlusion pose.
None never resets (the behaviour used in the logged experiments).
"""
import math

import numpy as np


class _Filter:
    def __init__(self, reset_gap_s=None):
        self.reset_gap_s = reset_gap_s
        self.out = None          # last filtered position
        self.t = None            # time of the last valid sample

    def reset(self):
        self.out, self.t = None, None

    def hold(self):
        return None if self.out is None else self.out.copy()

    def update(self, t, p):
        p = np.asarray(p, dtype=float)
        if self.out is None or (self.reset_gap_s is not None and t - self.t > self.reset_gap_s):
            self._start(p)
        else:
            self._step(t, p)
        self.t = t
        return self.out.copy()

    def _start(self, p):
        self.out = p.copy()

    def _step(self, t, p):
        raise NotImplementedError


class NoFilter(_Filter):
    """Passes the raw pose through (baseline)."""

    def _step(self, t, p):
        self.out = p.copy()


class EMAFilter(_Filter):
    """Exponential moving average: out += alpha * (raw - out). One step per sample."""

    def __init__(self, alpha=0.3, reset_gap_s=None):
        super().__init__(reset_gap_s)
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha

    def _step(self, t, p):
        self.out = self.out + self.alpha * (p - self.out)


def _smoothing(cutoff_hz, dt):
    tau = 1.0 / (2 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter(_Filter):
    """One-Euro filter (Casiez et al., CHI 2012) on 3D position.

    The cutoff rises with speed: cutoff = min_cutoff + beta * |velocity| (velocity in m/s), so the
    pose is smoothed heavily when the object is still and lightly when it moves fast.
    """

    def __init__(self, min_cutoff_hz=0.1, beta=30.0, d_cutoff_hz=1.0, reset_gap_s=None):
        super().__init__(reset_gap_s)
        self.min_cutoff_hz, self.beta, self.d_cutoff_hz = min_cutoff_hz, beta, d_cutoff_hz
        self.velocity = np.zeros(3)

    def _start(self, p):
        self.out = p.copy()
        self.velocity = np.zeros(3)

    def _step(self, t, p):
        dt = max(t - self.t, 1e-3)
        raw_velocity = (p - self.out) / dt
        self.velocity = self.velocity + _smoothing(self.d_cutoff_hz, dt) * (raw_velocity - self.velocity)
        cutoff = self.min_cutoff_hz + self.beta * np.linalg.norm(self.velocity)
        self.out = self.out + _smoothing(cutoff, dt) * (p - self.out)


def make_filter(name, alpha=0.3, min_cutoff_hz=0.1, beta=30.0, d_cutoff_hz=1.0, reset_gap_s=None):
    """name: 'ema', 'one_euro' or 'none'."""
    if name == "ema":
        return EMAFilter(alpha, reset_gap_s)
    if name == "one_euro":
        return OneEuroFilter(min_cutoff_hz, beta, d_cutoff_hz, reset_gap_s)
    if name == "none":
        return NoFilter(reset_gap_s)
    raise ValueError(f"unknown filter '{name}' (use ema, one_euro or none)")
