"""Run the live position filters (twin_pose/pose_filter.py) offline on logged raw poses, plus
slerp-based orientation filters (EMA, One-Euro) for the unfiltered logged quaternions.

Every function takes (t, P) with t in seconds (N,) and P raw positions (N, 3) or quaternions
(N, 4; x, y, z, w), with NaN rows for frames where the pose was not available, and returns the
filtered values (same shape). While the pose is lost the last output is held, as the logger does. Running them on the same logged raw data gives a
like-for-like raw vs filtered comparison.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "twin_pose"))
from pose_filter import EMAFilter, OneEuroFilter, _Filter, _smoothing  # noqa: E402


def run(filt, t, P):
    out = np.full_like(P, np.nan, dtype=float)
    for i, (ti, p) in enumerate(zip(t, P)):
        if np.isnan(p).any():
            held = filt.hold()
            if held is not None:
                out[i] = held
        else:
            out[i] = filt.update(ti, p)
    return out


def ema(t, P, alpha, reset_gap_s=None):
    return run(EMAFilter(alpha, reset_gap_s), t, P)


def one_euro(t, P, min_cutoff_hz, beta, d_cutoff_hz=1.0, reset_gap_s=None):
    return run(OneEuroFilter(min_cutoff_hz, beta, d_cutoff_hz, reset_gap_s), t, P)


# ---------------------------------------------------------------- orientation (quaternions)
# The live logger does not filter orientation. These filters smooth the quaternion (x, y, z, w) on
# the rotation manifold (slerp), so they can be compared with the position filters on the same
# logs. They follow the same streaming interface (update / hold / reset_gap_s) as pose_filter.py.

def quat_normalize(q):
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_angle(q0, q1):
    """Rotation angle (rad) between unit quaternions; q and -q are the same rotation."""
    dot = np.clip(np.abs(np.sum(np.asarray(q0) * np.asarray(q1), axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def slerp(q0, q1, k):
    """Move a fraction k of the way from q0 to q1 along the shortest arc."""
    q1 = q1 if np.dot(q0, q1) >= 0 else -q1
    dot = min(float(np.dot(q0, q1)), 1.0)
    if dot > 0.9995:                       # nearly identical: linear blend is exact enough
        return quat_normalize(q0 + k * (q1 - q0))
    theta = math.acos(dot)
    return (math.sin((1 - k) * theta) * q0 + math.sin(k * theta) * q1) / math.sin(theta)


class QuatEMAFilter(_Filter):
    """EMA on orientation: out = slerp(out, raw, alpha). Same alpha meaning as EMAFilter."""

    def __init__(self, alpha=0.3, reset_gap_s=None):
        super().__init__(reset_gap_s)
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha

    def _start(self, q):
        self.out = quat_normalize(q)

    def _step(self, t, q):
        self.out = slerp(self.out, quat_normalize(q), self.alpha)


class QuatOneEuroFilter(_Filter):
    """One-Euro filter on orientation: cutoff = min_cutoff + beta * angular speed (rad/s)."""

    def __init__(self, min_cutoff_hz=0.1, beta=1.0, d_cutoff_hz=1.0, reset_gap_s=None):
        super().__init__(reset_gap_s)
        self.min_cutoff_hz, self.beta, self.d_cutoff_hz = min_cutoff_hz, beta, d_cutoff_hz
        self.speed = 0.0

    def _start(self, q):
        self.out = quat_normalize(q)
        self.speed = 0.0

    def _step(self, t, q):
        q = quat_normalize(q)
        dt = max(t - self.t, 1e-3)
        raw_speed = quat_angle(self.out, q) / dt
        self.speed += _smoothing(self.d_cutoff_hz, dt) * (raw_speed - self.speed)
        cutoff = self.min_cutoff_hz + self.beta * self.speed
        self.out = slerp(self.out, q, _smoothing(cutoff, dt))


def quat_ema(t, Q, alpha, reset_gap_s=None):
    return run(QuatEMAFilter(alpha, reset_gap_s), t, Q)


def quat_one_euro(t, Q, min_cutoff_hz, beta, d_cutoff_hz=1.0, reset_gap_s=None):
    return run(QuatOneEuroFilter(min_cutoff_hz, beta, d_cutoff_hz, reset_gap_s), t, Q)
