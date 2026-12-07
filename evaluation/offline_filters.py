"""Run the live position filters (twin_pose/pose_filter.py) offline on logged raw poses.

Every function takes (t, P) with t in seconds (N,) and P raw positions (N, 3), with NaN rows for
frames where the pose was not available, and returns filtered positions (N, 3). While the pose is
lost the last output is held, as the logger does. Running them on the same logged raw data gives a
like-for-like raw vs filtered comparison.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "twin_pose"))
from pose_filter import EMAFilter, OneEuroFilter  # noqa: E402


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
