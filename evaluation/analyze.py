"""Ground-truth evaluation of the AprilTag digital twin (raw vs filtered pose).

Reads the five experiment logs + ground_truth.csv and writes, into evaluation/results/:
  results.md      results tables
  metrics.json    every number, machine-readable
  fig*.png        figures (300 dpi)

Usage (from the project root):
  python3 evaluation/analyze.py [--data final_experiment_data] [--out evaluation/results]

Conventions
  * Positions are the object tag in the world (tag 0) frame, metres in the logs, mm/cm here.
  * Ground truth is relative to the starting pose, so every measurement is taken relative to
    the first stationary plateau of its run.
  * "Raw" = Raw_X/Y/Z, "filtered" = Filtered_X/Y/Z (EMA, alpha = 0.3, position only).
    Orientation (QX..QW) is unfiltered in the logs; sections 7-8 filter it offline (slerp EMA and
    One-Euro, evaluation/offline_filters.py) and compare jitter, lag and accuracy for every filter.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from offline_filters import ema, one_euro, quat_ema, quat_one_euro, quat_angle  # noqa: E402

HERE = Path(__file__).parent
ROOT = HERE.parent
parser = argparse.ArgumentParser()
parser.add_argument("--data", default=str(ROOT / "final_experiment_data"))
parser.add_argument("--out", default=str(HERE / "results"))
args = parser.parse_args()
DATA, OUT = Path(args.data), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

FILES = {"stationary": "01_stationary.csv", "translation": "02_translation.csv",
         "rotation": "03_rotation.csv", "occlusion": "04_occlusion.csv",
         "response_delay": "05_response_delay.csv"}
LOGGED_ALPHA = 0.3
NOTED_COVER_S = 5.0          # what experiment_notes.txt says for each occlusion

# ---- figure style (reference palette, light mode; fixed slot per entity in every figure) ----
C_FILT, C_RAW, C_ALT = "#257de0", "#f47230", "#00b894"   # slot 1 filtered/EMA, 2 raw, 3 One-Euro
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#efefef"
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": INK2,
    "axes.edgecolor": "#b0b0b0", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "lines.linewidth": 1.6, "legend.frameon": False, "text.color": INK,
})


# Older matplotlib (e.g. Ubuntu 22.04's 3.5) cannot plot newer pandas Series directly.
_axes_plot = matplotlib.axes.Axes.plot
matplotlib.axes.Axes.plot = lambda self, *a, **k: _axes_plot(
    self, *[np.asarray(x) if isinstance(x, (pd.Series, pd.Index)) else x for x in a], **k)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- loading
def yaw_roll_pitch_deg(q):
    x, y, z, w = q.T
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    yaw = np.degrees(np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
    return yaw, roll, pitch


def yaw_deg(Q):
    """Unwrapped yaw (deg) of quaternions with NaN rows (NaN kept; unwrap over the valid rows)."""
    out = np.full(len(Q), np.nan)
    ok = ~np.isnan(Q).any(axis=1)
    if ok.any():
        out[ok] = yaw_roll_pitch_deg(Q[ok])[0]
    return out


def load(key):
    d = pd.read_csv(DATA / FILES[key])
    d["t"] = d.Timestamp - d.Timestamp.iloc[0]
    d["valid"] = (d.Tracking_Status == "Detected") & d[["Raw_X", "Raw_Y", "Raw_Z"]].notna().all(axis=1)
    d["yaw"], d["roll"], d["pitch"] = yaw_roll_pitch_deg(d[["QX", "QY", "QZ", "QW"]].values)
    return d


RAW, FILT = ["Raw_X", "Raw_Y", "Raw_Z"], ["Filtered_X", "Filtered_Y", "Filtered_Z"]
QUAT = ["QX", "QY", "QZ", "QW"]
D = {k: load(k) for k in FILES}
GT = pd.read_csv(DATA / "ground_truth.csv")
M = {}   # all metrics


# ---------------------------------------------------------------- helpers
def plateaus(t, s, pp_thr, min_len_s, merge_thr, win_s=1.0):
    """Stationary stretches of signal s: windows whose peak-to-peak < pp_thr.

    Returns [(t_start, t_end, median)], merging neighbours whose medians differ < merge_thr.
    """
    t, s = np.asarray(t), np.asarray(s)
    still = np.zeros(len(s), bool)
    for i in range(len(s)):
        m = np.abs(t - t[i]) <= win_s / 2
        still[i] = np.ptp(s[m]) < pp_thr
    runs, i = [], 0
    while i < len(s):
        if still[i]:
            j = i
            while j + 1 < len(s) and still[j + 1] and t[j + 1] - t[j] < 0.5:
                j += 1
            if t[j] - t[i] >= min_len_s:
                runs.append([t[i], t[j], np.median(s[i:j + 1])])
            i = j + 1
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and abs(r[2] - merged[-1][2]) < merge_thr:
            a = merged[-1]
            m = (t >= a[0]) & (t <= r[1])
            merged[-1] = [a[0], r[1], np.median(s[m])]
        else:
            merged.append(r)
    return [tuple(r) for r in merged]


def crossing_time(t, x, t0, t1, a, b, frac):
    """First time after t0 (searching to t1) where x has gone `frac` of the way from a to b."""
    sgn, target = np.sign(b - a), frac * abs(b - a)
    idx = np.where((t >= t0) & (t <= t1))[0]
    for k in idx:
        if k > 0 and sgn * (x[k] - a) >= target:
            x0, x1 = sgn * (x[k - 1] - a), sgn * (x[k] - a)
            if x1 == x0 or x0 >= target:
                return t[k]
            return t[k - 1] + (target - x0) / (x1 - x0) * (t[k] - t[k - 1])
    return np.nan


def motion_axis(d, plats):
    """Unit vector of the main motion direction, from the plateau centres (PCA)."""
    centres = np.array([d.loc[(d.t >= a) & (d.t <= b) & d.valid, RAW].median().values
                        for a, b, _ in plats])
    c = centres - centres.mean(axis=0)
    return np.linalg.svd(c, full_matrices=False)[2][0]


def step_lags(t, raw, filt, plats):
    """Raw vs filtered timing for every transition between consecutive plateaus."""
    rows = []
    for (a0, a1, a), (b0, b1, b) in zip(plats[:-1], plats[1:]):
        t0, t1 = a1 - 0.3, b0 + 3.0
        r50, f50 = (crossing_time(t, x, t0, t1, a, b, 0.5) for x in (raw, filt))
        r90, f90 = (crossing_time(t, x, t0, t1, a, b, 0.9) for x in (raw, filt))
        r10 = crossing_time(t, raw, t0, t1, a, b, 0.1)
        rows.append(dict(t=r50, size=b - a, move_10_90_ms=1000 * (r90 - r10),
                         lag50_ms=1000 * (f50 - r50), lag90_ms=1000 * (f90 - r90)))
    return rows


def dropouts(d, gap_s=0.5):
    """Periods with no valid pose: gaps between consecutive valid samples longer than gap_s."""
    v = d[d.valid].reset_index(drop=True)
    out = []
    for i in np.where(v.t.diff() > gap_s)[0]:
        pre, post = v.iloc[i - 1], v.iloc[i]
        # median of 5 samples on each side, so one noisy sample does not count as motion
        before = v.iloc[max(0, i - 5):i][RAW].median().values
        settle = v.iloc[i + 1:i + 6][RAW].median().values
        lost = d[(d.t > pre.t) & (d.t < post.t) & (d.Tracking_Status == "Lost")]
        out.append(dict(
            start=pre.t, end=post.t, duration_s=post.t - pre.t,
            lost_flag_after_s=(lost.t.iloc[0] - pre.t) if len(lost) else np.nan,
            moved_mm=1000 * np.linalg.norm(settle - before),
            first_raw_err_mm=1000 * np.linalg.norm(post[RAW].values.astype(float) - settle),
            first_filt_err_mm=1000 * np.linalg.norm(post[FILT].values.astype(float) - settle)))
    return out


def jitter(P):
    """Per-axis SD (mm) and 3D RMS deviation from the mean (mm)."""
    P = P[~np.isnan(P).any(axis=1)]
    dev = P - P.mean(axis=0)
    return dev.std(axis=0) * 1000, float(np.sqrt((dev ** 2).sum(axis=1).mean()) * 1000)


def orient_jitter(Q):
    """RMS angle (deg) of each orientation from the mean orientation, plus roll/pitch/yaw SD (deg)."""
    Q = Q[~np.isnan(Q).any(axis=1)]
    q_mean = np.linalg.eigh(Q.T @ Q)[1][:, -1]          # average rotation (Markley et al. 2007)
    yaw, roll, pitch = yaw_roll_pitch_deg(Q)
    return (float(np.degrees(np.sqrt(np.mean(quat_angle(Q, q_mean) ** 2)))),
            dict(roll=float(roll.std()), pitch=float(pitch.std()), yaw=float(yaw.std())))


def raw_quats(d):
    """Logged quaternions with NaN where no pose was available (the logger holds them there)."""
    Q = d[QUAT].values.astype(float)
    Q[~d.valid.values] = np.nan
    return Q


# ================================================================ 0. sanity / logging
chk = ema(D["stationary"].t.values, D["stationary"][RAW].values, LOGGED_ALPHA)
M["logged_filter_check_max_diff_m"] = float(np.nanmax(np.abs(chk - D["stationary"][FILT].values)))
M["logging"] = {}
for k, d in D.items():
    dt = d.t[d.valid].diff().dropna()
    M["logging"][k] = dict(duration_s=float(d.t.iloc[-1]), samples=int(d.valid.sum()),
                           median_rate_hz=float(1 / dt.median()),
                           missed_short_gaps=int(((dt > 0.15) & (dt <= 0.5)).sum()))

# ================================================================ 1. stationary jitter
d = D["stationary"]
st = {}
for name, cols in (("raw", RAW), ("filtered", FILT)):
    sd, rms = jitter(d[cols].values)
    P = d[cols].values
    st[name] = dict(sd_xyz_mm=sd.round(3).tolist(), rms3d_mm=round(rms, 3),
                    peak_to_peak_xyz_mm=(np.ptp(P, axis=0) * 1000).round(2).tolist())
st["orientation_sd_deg"] = dict(roll=float(d.roll.std()), pitch=float(d.pitch.std()),
                                yaw=float(d.yaw.std()))
st["jitter_reduction_factor"] = st["raw"]["rms3d_mm"] / st["filtered"]["rms3d_mm"]
M["stationary"] = st

fig, axes = plt.subplots(3, 1, figsize=(7.5, 5.2), sharex=True, sharey=True)
mean = d[RAW].mean().values
for ax, i, axis in zip(axes, range(3), "XYZ"):
    ax.plot(d.t, (d[RAW[i]] - mean[i]) * 1000, color=C_RAW, lw=1.2, label="Raw")
    ax.plot(d.t, (d[FILT[i]] - mean[i]) * 1000, color=C_FILT, lw=2, label="Filtered (EMA, α = 0.3)")
    ax.set_ylabel(f"{axis} − mean (mm)")
    ax.text(1.01, 0.5, f"SD raw {st['raw']['sd_xyz_mm'][i]:.2f} mm\nSD filt {st['filtered']['sd_xyz_mm'][i]:.2f} mm",
            transform=ax.transAxes, va="center", fontsize=9, color=INK2)
axes[0].legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.32))
axes[0].set_title("Stationary box: position jitter, raw vs filtered", pad=26)
axes[-1].set_xlabel("Time (s)")
save(fig, "fig1_stationary_jitter.png")


# ================================================================ 2. translation accuracy
def gt_values(exp):
    return GT[GT.Experiment == exp].reset_index(drop=True)


def translation_eval(key, exp):
    d = D[key]
    v = d[d.valid]
    # plateau detection on the axis with the largest spread (the motion axis)
    ax_i = int(np.argmax(v[RAW].std().values))
    plats = plateaus(v.t.values, v[RAW[ax_i]].values, pp_thr=0.004, min_len_s=1.5, merge_thr=0.01)
    gt = gt_values(exp)
    note = ""
    if len(plats) != len(gt):
        note = f"found {len(plats)} plateaus, ground truth has {len(gt)} stages"
        plats = sorted(sorted(plats, key=lambda p: p[1] - p[0])[-len(gt):])
    u = motion_axis(d, plats)
    centre = lambda cols, a, b: d.loc[(d.t >= a) & (d.t <= b) & d.valid, cols].median().values
    start = centre(RAW, *plats[0][:2])
    disp = [(centre(RAW, a, b) - start) for a, b, _ in plats]
    # orient the axis so the first non-zero stage has the sign of its ground truth
    k = next(i for i, g in enumerate(gt.Actual_Value) if g != 0)
    if np.sign(disp[k] @ u) != np.sign(gt.Actual_Value[k]):
        u = -u
    rows = []
    for (a, b, _), dv, (_, g) in zip(plats, disp, gt.iterrows()):
        along = 100 * float(dv @ u)
        off = 1000 * float(np.linalg.norm(dv - (dv @ u) * u))
        rows.append(dict(stage=g.Stage, t_start=a, t_end=b, actual_cm=float(g.Actual_Value),
                         measured_cm=along, error_mm=10 * (along - g.Actual_Value), off_axis_mm=off))
    nz = [r for r in rows if r["actual_cm"] != 0]
    s = d[RAW].values @ u
    sf = d[FILT].values @ u
    lags = step_lags(d.t.values, s, sf, [(a, b, float(centre(RAW, a, b) @ u)) for a, b, _ in plats])
    return dict(axis_world=u.round(3).tolist(), stages=rows, note=note,
                mean_abs_error_mm=float(np.mean([abs(r["error_mm"]) for r in rows[1:]])),
                scale_factor=float(np.mean([r["measured_cm"] / r["actual_cm"] for r in nz])),
                return_to_start_spread_mm=float(10 * np.ptp([r["measured_cm"] for r in rows if r["actual_cm"] == 0])),
                steps=lags), (s, sf, start @ u, plats)


M["translation"], tr_sig = translation_eval("translation", "Translation")
M["response_delay"], rd_sig = translation_eval("response_delay", "Response_Delay")

d = D["translation"]
s, sf, s0, plats = tr_sig
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.plot(d.t, (s - s0) * 100, color=C_RAW, lw=1.2, label="Raw")
ax.plot(d.t, (sf - s0) * 100, color=C_FILT, lw=2, label="Filtered (EMA, α = 0.3)")
for r in M["translation"]["stages"]:
    ax.hlines(r["actual_cm"], r["t_start"], r["t_end"], colors=INK, linestyles=(0, (4, 2)), lw=1.4)
    ax.annotate(f"{r['measured_cm']:+.2f} cm\n(GT {r['actual_cm']:+.0f})", ((r["t_start"] + r["t_end"]) / 2, r["actual_cm"]),
                xytext=(0, 14 if r["actual_cm"] >= 0 else -30), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
ax.plot([], [], color=INK, ls=(0, (4, 2)), lw=1.4, label="Ground truth")
ax.set_ylim(-8, 8)
ax.set(xlabel="Time (s)", ylabel="Displacement along motion axis (cm)")
ax.set_title("Translation: measured displacement vs ground truth (0, +5, 0, −5, 0 cm)")
ax.legend(loc="upper right", ncol=1, fontsize=9)
save(fig, "fig2_translation.png")

# ================================================================ 3. rotation accuracy
d = D["rotation"]
v = d[d.valid]
plats = plateaus(v.t.values, v.yaw.values, pp_thr=3.0, min_len_s=1.5, merge_thr=2.0)  # yaw is noisier (±1.5°) when the tag is oblique
gt = gt_values("Rotation")
rot_note = ""
if len(plats) != len(gt):
    rot_note = f"found {len(plats)} plateaus, ground truth has {len(gt)} stages"
    plats = sorted(sorted(plats, key=lambda p: p[1] - p[0])[-len(gt):])
yaw0 = plats[0][2]
rot_plats = plats
sign = 1.0 if (plats[int(np.argmax(np.abs(gt.Actual_Value)))][2] - yaw0) * gt.Actual_Value.abs().max() > 0 else -1.0
rows = []
for (a, b, yaw_med), (_, g) in zip(plats, gt.iterrows()):
    m = (d.t >= a) & (d.t <= b) & d.valid
    rows.append(dict(stage=g.Stage, t_start=a, t_end=b, actual_deg=float(g.Actual_Value),
                     measured_deg=float(sign * (yaw_med - yaw0)), error_deg=float(sign * (yaw_med - yaw0) - g.Actual_Value),
                     tilt_change_deg=float(np.hypot(d.roll[m].median() - d.roll[d.t <= plats[0][1]].median(),
                                                    d.pitch[m].median() - d.pitch[d.t <= plats[0][1]].median()))))
M["rotation"] = dict(stages=rows, note=rot_note,
                     mean_abs_error_deg=float(np.mean([abs(r["error_deg"]) for r in rows[1:]])),
                     dropouts=dropouts(d))

fig, ax = plt.subplots(figsize=(7.5, 3.6))
for o in M["rotation"]["dropouts"]:
    ax.axvspan(o["start"], o["end"], color=SHADE, zorder=0)
    ax.text((o["start"] + o["end"]) / 2, 101, f"tag lost\n{o['duration_s']:.1f} s", ha="center", va="top", fontsize=8.5, color=INK2)
yaw_plot = d.yaw.where(d.valid)
ax.plot(d.t, sign * (yaw_plot - yaw0), color=C_RAW, lw=1.6, label="Measured yaw (raw, unfiltered)")
for r in rows:
    ax.hlines(r["actual_deg"], r["t_start"], r["t_end"], colors=INK, linestyles=(0, (4, 2)), lw=1.4)
    ax.annotate(f"{r['measured_deg']:.1f}°", ((r["t_start"] + r["t_end"]) / 2, max(r["actual_deg"], r["measured_deg"])),
                xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5)
ax.plot([], [], color=INK, ls=(0, (4, 2)), lw=1.4, label="Ground truth")
ax.set_ylim(-10, 105)
ax.set(xlabel="Time (s)", ylabel="Yaw relative to start (°)")
ax.set_title("Rotation: measured yaw vs ground truth (0, 45, 90, 0°)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.1), fontsize=9)
save(fig, "fig3_rotation.png")

# ================================================================ 4. response delay (filter lag)
d = D["response_delay"]
s, sf, s0, plats = rd_sig
steps = M["response_delay"]["steps"]
fig, axes = plt.subplots(1, len(steps), figsize=(7.5, 2.9), sharey=False)
for ax, st_ in zip(axes, steps):
    m = (d.t > st_["t"] - 0.8) & (d.t < st_["t"] + 1.4)
    ax.plot(d.t[m] - st_["t"], (s[m] - s0) * 100, "-o", color=C_RAW, ms=3.5, lw=1.4, label="Raw")
    ax.plot(d.t[m] - st_["t"], (sf[m] - s0) * 100, "-o", color=C_FILT, ms=3.5, lw=2, label="Filtered (EMA, α = 0.3)")
    ax.set_title(f"{st_['size'] * 100:+.1f} cm step\nlag {st_['lag50_ms']:.0f} / {st_['lag90_ms']:.0f} ms", fontsize=9.5,
                 loc="center", fontweight="normal")
    ax.set_xlabel("t − raw 50% (s)", fontsize=8.5)
axes[0].set_ylabel("Displacement (cm)")
fig.text(0.01, 0.885, "Lag = how much later the filtered pose reaches 50% / 90% of the move", fontsize=8.5, color=INK2)
fig.suptitle("Fast moves: filtered pose lags the raw pose", x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout()
save(fig, "fig4_response_delay.png")
lag50 = [x["lag50_ms"] for x in steps]
lag90 = [x["lag90_ms"] for x in steps]
dt_med = 1 / M["logging"]["response_delay"]["median_rate_hz"]
M["filter_lag"] = dict(lag50_ms_median=float(np.median(lag50)), lag90_ms_median=float(np.median(lag90)),
                       theory_group_delay_ms=1000 * dt_med * (1 - LOGGED_ALPHA) / LOGGED_ALPHA,
                       sample_period_ms=1000 * dt_med)

# ================================================================ 5. occlusion
d = D["occlusion"]
occ = dropouts(d)
v = d[d.valid]
M["occlusion"] = dict(events=occ, noted_cover_s=NOTED_COVER_S,
                      availability_pct=float(100 * (1 - sum(o["duration_s"] for o in occ) / d.t.iloc[-1])))
fig, ax = plt.subplots(figsize=(7.5, 3.2))
mx = v[RAW].mean().values
for o in occ:
    ax.axvspan(o["start"], o["end"], color=SHADE, zorder=0)
    ax.text((o["start"] + o["end"]) / 2, 0.97, f"tag 1 covered\nno pose for {o['duration_s']:.1f} s\n'Lost' flagged after {o['lost_flag_after_s']:.1f} s",
            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color=INK2)
tt, rx = d.t.values.copy(), d.Raw_X.values.copy()
for o in occ:   # break the raw line across each gap instead of drawing a fake ramp
    k = np.searchsorted(tt, o["start"], side="right")
    tt, rx = np.insert(tt, k, o["start"] + 1e-3), np.insert(rx, k, np.nan)
ax.plot(tt, (rx - mx[0]) * 1000, color=C_RAW, lw=1.2, label="Raw X")
ax.plot(d.t, (d.Filtered_X - mx[0]) * 1000, color=C_FILT, lw=2, drawstyle="steps-post", label="Filtered X (holds last value)")
for o in occ:
    first = d[d.t >= o["end"] - 1e-6].iloc[0]
    if o["first_raw_err_mm"] > 10:
        ax.annotate(f"first sample after\nreacquisition: {o['first_raw_err_mm']:.0f} mm off", (o["end"], (first.Raw_X - mx[0]) * 1000),
                    xytext=(12, -4), textcoords="offset points", fontsize=8.5, va="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set(xlabel="Time (s)", ylabel="X − mean (mm)", ylim=(-28, 22))
ax.set_title("Occlusion: tracking loss and reacquisition")
ax.legend(loc="lower left", ncol=1, fontsize=9)
save(fig, "fig5_occlusion.png")

# ================================================================ 6. filter trade-off (offline)
ds, dr = D["stationary"], D["response_delay"]
rd_plats = rd_sig[3]
u = np.array(M["response_delay"]["axis_world"])


def evaluate(fn):
    js = jitter(fn(ds.t.values, ds[RAW].values))[1]
    filt = fn(dr.t.values, dr[RAW].values) @ u
    raw = dr[RAW].values @ u
    levels = [(a, b, float(np.median(raw[(dr.t >= a).values & (dr.t <= b).values]))) for a, b, _ in rd_plats]
    lg = step_lags(dr.t.values, raw, filt, levels)
    return js, float(np.median([x["lag50_ms"] for x in lg])), float(np.median([x["lag90_ms"] for x in lg]))


raw_j = jitter(ds[RAW].values)[1]
alphas = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
ema_rows = [dict(alpha=a, **dict(zip(["jitter_mm", "lag50_ms", "lag90_ms"], evaluate(lambda t, P, a=a: ema(t, P, a)))))
            for a in alphas]
OE_MIN_CUTOFF = 0.1           # Hz; jitter/lag barely depend on it at 10 Hz, beta is the real knob
betas = [2.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0]
oe_rows = [dict(min_cutoff_hz=OE_MIN_CUTOFF, beta=b, **dict(zip(["jitter_mm", "lag50_ms", "lag90_ms"],
           evaluate(lambda t, P, b=b: one_euro(t, P, OE_MIN_CUTOFF, b))))) for b in betas]
target = next(r for r in ema_rows if r["alpha"] == LOGGED_ALPHA)
# fairest comparison: the most responsive One-Euro setting that is at least as smooth as the logged EMA
# (an actual grid point, no extrapolation)
best = min((r for r in oe_rows if r["jitter_mm"] <= target["jitter_mm"]), key=lambda r: r["lag50_ms"])
best_beta = best["beta"]
M["filter_sweep"] = dict(raw_jitter_mm=raw_j, ema=ema_rows, one_euro=oe_rows, recommended_one_euro=best,
                         note="parameters chosen on the same recordings they are evaluated on (small dataset)")

fig, ax = plt.subplots(figsize=(7.5, 4.2))
e = pd.DataFrame(ema_rows)
o = pd.DataFrame(oe_rows)
ax.plot(e.lag50_ms, e.jitter_mm, "-o", color=C_FILT, ms=5, lw=2, label="EMA (α sweep)")
ax.plot(o.lag50_ms, o.jitter_mm, "-s", color=C_ALT, ms=5, lw=2, label=f"One-Euro (min cutoff {OE_MIN_CUTOFF:g} Hz, β sweep)")
ax.plot([0], [raw_j], "D", color=C_RAW, ms=8, label="Raw (no filter)")
ax.annotate(f"One-Euro β={best_beta:g}\nsmoother than α=0.3,\n{target['lag50_ms'] / best['lag50_ms']:.1f}× less lag", (best["lag50_ms"], best["jitter_mm"]),
            xytext=(260, 0.3), textcoords="data", fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
for _, r in e.iterrows():
    ax.annotate(f"α={r.alpha:g}", (r.lag50_ms, r.jitter_mm), xytext=(5, 4), textcoords="offset points", fontsize=8, color=INK2)
ax.annotate("logged setting\n(α = 0.3)", (target["lag50_ms"], target["jitter_mm"]), xytext=(25, 30),
            textcoords="offset points", fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set(xlabel="Lag on fast 5 cm moves, 50% point (ms)  →  less responsive",
       ylabel="Stationary jitter, 3D RMS (mm)", xlim=(-15, None), ylim=(0, None))
ax.set_title("Jitter vs lag trade-off (all filters run offline on the same raw logs)")
ax.legend(loc="upper right", fontsize=9)
save(fig, "fig6_filter_tradeoff.png")

# ================================================================ 7. orientation filtering (offline)
# The logs carry raw orientation only. Run slerp EMA / One-Euro on the logged quaternions:
# jitter on the stationary run, lag and accuracy on the rotation run (yaw = the turned axis).
dq_s, dq_r = D["stationary"], D["rotation"]
Qs, Qr = raw_quats(dq_s), raw_quats(dq_r)
yaw_r_raw = yaw_deg(Qr)
rot_sign = 1.0 if M["rotation"]["stages"][2]["measured_deg"] * (rot_plats[2][2] - rot_plats[0][2]) > 0 else -1.0
rot_gt = gt_values("Rotation").Actual_Value.values
BIG_TURN_DEG = 10.0     # transitions smaller than this (45° -> 45°) have no meaningful 50%/90% point
ROT_GAPS = [(o["start"], o["end"]) for o in M["rotation"]["dropouts"]]
# turns used for lag: big, and not overlapping a tracking loss (that would measure recovery, not filtering)
LAG_TURNS = [i for i, (p, q) in enumerate(zip(rot_plats[:-1], rot_plats[1:]))
             if abs(q[2] - p[2]) > BIG_TURN_DEG and not any(g0 < q[0] + 3.0 and g1 > p[1] - 0.3 for g0, g1 in ROT_GAPS)]


def plateau_level(t, x, a, b):
    m = (t >= a) & (t <= b) & ~np.isnan(x)
    return float(np.median(x[m]))


def rotation_accuracy(yaw):
    """Mean |yaw error| (deg) over the non-start stages, from the plateau medians of `yaw`."""
    t = dq_r.t.values
    lv = [plateau_level(t, yaw, a, b) for a, b, _ in rot_plats]
    meas = [rot_sign * (v - lv[0]) for v in lv]
    return float(np.mean(np.abs(np.array(meas[1:]) - rot_gt[1:]))), meas


def evaluate_q(fn):
    jit_deg = orient_jitter(fn(dq_s.t.values, Qs))[0]
    t = dq_r.t.values
    yaw_f = yaw_deg(fn(t, Qr))
    lv = [(a, b, plateau_level(t, yaw_r_raw, a, b)) for a, b, _ in rot_plats]
    lg = [x for i, x in enumerate(step_lags(t, yaw_r_raw, yaw_f, lv)) if i in LAG_TURNS]
    return dict(jitter_deg=jit_deg, lag50_ms=float(np.nanmedian([x["lag50_ms"] for x in lg])),
                lag90_ms=float(np.nanmedian([x["lag90_ms"] for x in lg])),
                rot_err_deg=rotation_accuracy(yaw_f)[0]), yaw_f


raw_jit_deg, raw_rpy_sd = orient_jitter(Qs)
q_ema_rows = [dict(alpha=a, **evaluate_q(lambda t, Q, a=a: quat_ema(t, Q, a))[0]) for a in alphas]
Q_OE_MIN_CUTOFF = 0.1
q_betas = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0]   # rad/s-based, so a different scale from position β
q_oe_rows = [dict(min_cutoff_hz=Q_OE_MIN_CUTOFF, beta=b, **evaluate_q(lambda t, Q, b=b: quat_one_euro(t, Q, Q_OE_MIN_CUTOFF, b))[0])
             for b in q_betas]
q_target = next(r for r in q_ema_rows if r["alpha"] == LOGGED_ALPHA)
q_ok = [r for r in q_oe_rows if r["jitter_deg"] <= q_target["jitter_deg"]]
q_best = min(q_ok, key=lambda r: r["lag50_ms"]) if q_ok else min(q_oe_rows, key=lambda r: r["jitter_deg"])
M["orientation_filter"] = dict(raw_jitter_deg=raw_jit_deg, raw_rpy_sd_deg=raw_rpy_sd,
                               raw_rot_err_deg=rotation_accuracy(yaw_r_raw)[0],
                               ema=q_ema_rows, one_euro=q_oe_rows, recommended_one_euro=q_best,
                               lag_turns_deg=[round(rot_sign * (rot_plats[i + 1][2] - rot_plats[i][2]), 1) for i in LAG_TURNS],
                               note="offline only (orientation is not filtered live); lag from the big turns of the "
                                    "rotation run that do not overlap a tracking loss; parameters chosen on the evaluation data")

# fig 7: traces (stationary jitter, rotation turn) + jitter/lag trade-off
q_ema_fn = lambda t, Q: quat_ema(t, Q, LOGGED_ALPHA)
q_oe_fn = lambda t, Q: quat_one_euro(t, Q, Q_OE_MIN_CUTOFF, q_best["beta"])
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
ax = axes[0]
ys_raw = yaw_deg(Qs)
ys_mean = np.nanmean(ys_raw)
ax.plot(dq_s.t, ys_raw - ys_mean, color=C_RAW, lw=1.1, label="Raw")
ax.plot(dq_s.t, yaw_deg(q_ema_fn(dq_s.t.values, Qs)) - ys_mean, color=C_FILT, lw=1.8, label=f"EMA α = {LOGGED_ALPHA}")
ax.plot(dq_s.t, yaw_deg(q_oe_fn(dq_s.t.values, Qs)) - ys_mean, color=C_ALT, lw=1.8, label=f"One-Euro β = {q_best['beta']:g}")
ax.set(xlabel="Time (s)", ylabel="Yaw − mean (°)")
ax.set_title("Stationary: yaw jitter")
ax.legend(loc="lower left", fontsize=8, ncol=1)
ax = axes[1]
# zoom on the largest turn used for the lag numbers
k = max(LAG_TURNS, key=lambda i: abs(rot_plats[i + 1][2] - rot_plats[i][2]))
z0, z1 = rot_plats[k][1] - 1.5, rot_plats[k + 1][0] + 2.5
m = ((dq_r.t >= z0) & (dq_r.t <= z1)).values
y0 = rot_plats[0][2]
ax.plot(dq_r.t[m], rot_sign * (yaw_r_raw[m] - y0), "-o", ms=2.5, color=C_RAW, lw=1.2, label="Raw")
ax.plot(dq_r.t[m], rot_sign * (yaw_deg(q_ema_fn(dq_r.t.values, Qr))[m] - y0), color=C_FILT, lw=1.8, label=f"EMA α = {LOGGED_ALPHA}")
ax.plot(dq_r.t[m], rot_sign * (yaw_deg(q_oe_fn(dq_r.t.values, Qr))[m] - y0), color=C_ALT, lw=1.8, label=f"One-Euro β = {q_best['beta']:g}")
ax.set(xlabel="Time (s)", ylabel="Yaw relative to start (°)")
ax.set_title("Rotation run: largest turn")
ax = axes[2]
e, o = pd.DataFrame(q_ema_rows), pd.DataFrame(q_oe_rows)
ax.plot(e.lag50_ms, e.jitter_deg, "-o", color=C_FILT, ms=5, lw=2, label="EMA (α sweep)")
ax.plot(o.lag50_ms, o.jitter_deg, "-s", color=C_ALT, ms=5, lw=2, label="One-Euro (β sweep)")
ax.plot([0], [raw_jit_deg], "D", color=C_RAW, ms=8, label="Raw (logged)")
for _, r in e.iterrows():
    ax.annotate(f"α={r.alpha:g}", (r.lag50_ms, r.jitter_deg), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=INK2)
for _, r in o.iterrows():
    if r.beta in (q_betas[0], q_best["beta"], q_betas[-1]):
        ax.annotate(f"β={r.beta:g}", (r.lag50_ms, r.jitter_deg), xytext=(5, -10), textcoords="offset points", fontsize=7.5, color=INK2)
ax.set(xlabel="Lag on turns, 50% point (ms)", ylabel="Stationary jitter, RMS angle (°)", xlim=(-15, None), ylim=(0, None))
ax.set_title("Orientation: jitter vs lag")
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
save(fig, "fig7_orientation_filter.png")


# ================================================================ 8. accuracy comparison per filter
# Run each candidate filter on the raw logs and measure, with the same plateau windows as above,
# how far the settled readings are from ground truth. Holds are long (~10 s), so a filter only costs
# accuracy if it is still settling inside the plateau window.
def translation_accuracy(key, sig, fn):
    d = D[key]
    u_ = np.array(M[key]["axis_world"])
    s_ = fn(d.t.values, d[RAW].values) @ u_
    t = d.t.values
    lv = [plateau_level(t, s_, a, b) for a, b, _ in sig[3]]
    meas = 100 * (np.array(lv) - lv[0])
    act = np.array([r["actual_cm"] for r in M[key]["stages"]])
    return float(np.mean(np.abs(10 * (meas[1:] - act[1:]))))


ident = lambda t, P: P
CANDIDATES = [
    ("Raw", "—", ident, ident),
    ("EMA", f"α = {LOGGED_ALPHA} (logged position setting)", lambda t, P: ema(t, P, LOGGED_ALPHA), q_ema_fn),
    ("One-Euro", f"pos β = {best_beta:g}, orient β = {q_best['beta']:g}",
     lambda t, P: one_euro(t, P, OE_MIN_CUTOFF, best_beta), q_oe_fn),
]
cmp_rows = []
for name, setting, pf, qf in CANDIDATES:
    pos_ev = evaluate(pf) if pf is not ident else (raw_j, 0.0, 0.0)
    q_ev = evaluate_q(qf)[0] if qf is not ident else dict(jitter_deg=raw_jit_deg, lag50_ms=0.0, lag90_ms=0.0,
                                                          rot_err_deg=M["orientation_filter"]["raw_rot_err_deg"])
    cmp_rows.append(dict(filter=name, setting=setting, pos_jitter_mm=pos_ev[0], pos_lag50_ms=pos_ev[1],
                         trans_err_mm=translation_accuracy("translation", tr_sig, pf),
                         fast_trans_err_mm=translation_accuracy("response_delay", rd_sig, pf),
                         orient_jitter_deg=q_ev["jitter_deg"], orient_lag50_ms=q_ev["lag50_ms"],
                         rot_err_deg=q_ev["rot_err_deg"]))
M["accuracy_comparison"] = cmp_rows


# ================================================================ results.md
tr, rd, ro = M["translation"], M["response_delay"], M["rotation"]
ms = lambda x: "not reached" if np.isnan(x) else f"{x:.0f}"
L = []
w = L.append
w("# Experiment results (generated by evaluation/analyze.py; do not edit by hand)\n")
w(f"Logged filter: EMA on position, α = {LOGGED_ALPHA} (offline re-run matches the log to "
  f"{M['logged_filter_check_max_diff_m']:.1e} m). Orientation is unfiltered. Logging rate ≈ "
  f"{M['logging']['stationary']['median_rate_hz']:.1f} Hz (subscriber side).\n")
w("## Summary\n")
w("| Metric | Raw | Filtered (EMA α = 0.3) |\n|---|---|---|")
w(f"| Stationary jitter, 3D RMS | {st['raw']['rms3d_mm']:.2f} mm | {st['filtered']['rms3d_mm']:.2f} mm ({st['jitter_reduction_factor']:.1f}× lower) |")
w(f"| Stationary jitter, SD X / Y / Z | {' / '.join(f'{v:.2f}' for v in st['raw']['sd_xyz_mm'])} mm | {' / '.join(f'{v:.2f}' for v in st['filtered']['sd_xyz_mm'])} mm |")
w(f"| Orientation jitter, SD roll / pitch / yaw | {st['orientation_sd_deg']['roll']:.2f} / {st['orientation_sd_deg']['pitch']:.2f} / {st['orientation_sd_deg']['yaw']:.2f}° | (not filtered) |")
w(f"| Translation error, mean abs (5 cm moves) | {tr['mean_abs_error_mm']:.1f} mm | same once settled |")
w(f"| Rotation error, mean abs (45° / 90° turns) | {ro['mean_abs_error_deg']:.1f}° | (not filtered) |")
w(f"| Lag on fast moves, 50% / 90% point | 0 (reference) | {M['filter_lag']['lag50_ms_median']:.0f} / {M['filter_lag']['lag90_ms_median']:.0f} ms |")
w(f"| Pose available during occlusion run | {M['occlusion']['availability_pct']:.0f}% of the time | same |\n")
w(f"Orientation filtered offline with a slerp EMA (α = {LOGGED_ALPHA}): RMS angle jitter {raw_jit_deg:.3f}° → "
  f"{q_target['jitter_deg']:.3f}°, {q_target['lag50_ms']:.0f} ms lag on turns. See the orientation and accuracy sections.\n")

w("## Translation (0, +5, 0, −5, 0 cm)\n")
w(f"Motion axis in the world frame: {tr['axis_world']} (\"right\" is +). Off-axis = drift perpendicular to it.\n")
w("| Stage | Ground truth (cm) | Measured (cm) | Error (mm) | Off-axis (mm) |\n|---|---|---|---|---|")
for r in tr["stages"]:
    w(f"| {r['stage']} | {r['actual_cm']:+.0f} | {r['measured_cm']:+.2f} | {r['error_mm']:+.1f} | {r['off_axis_mm']:.1f} |")
w(f"\nMoves read {100 * (tr['scale_factor'] - 1):+.1f}% too large on average (scale factor {tr['scale_factor']:.3f}); "
  f"the \"back to start\" positions spread over {tr['return_to_start_spread_mm']:.1f} mm.\n")
w("Response-delay run (fast moves, same nominal ±5 cm):\n")
w("| Stage | Ground truth (cm) | Measured (cm) | Error (mm) |\n|---|---|---|---|")
for r in rd["stages"]:
    w(f"| {r['stage']} | {r['actual_cm']:+.0f} | {r['measured_cm']:+.2f} | {r['error_mm']:+.1f} |")
w(f"\nScale factor {rd['scale_factor']:.3f}; back-to-start spread {rd['return_to_start_spread_mm']:.1f} mm.\n")

w("## Rotation (0, 45, 90, 0°)\n")
w("| Stage | Ground truth (°) | Measured yaw (°) | Error (°) | Tilt change (°) |\n|---|---|---|---|---|")
for r in ro["stages"]:
    w(f"| {r['stage']} | {r['actual_deg']:.0f} | {r['measured_deg']:.1f} | {r['error_deg']:+.1f} | {r['tilt_change_deg']:.1f} |")
for o_ in ro["dropouts"]:
    w(f"\nUnplanned tracking loss during the turn: no pose for {o_['duration_s']:.1f} s at t = {o_['start']:.1f} s.")
w("")

w("## Filter lag (response-delay run)\n")
w("| Step | Size (cm) | Raw 10–90% move (ms) | Lag at 50% (ms) | Lag at 90% (ms) |\n|---|---|---|---|---|")
for i, x in enumerate(steps, 1):
    w(f"| {i} | {100 * x['size']:+.1f} | {x['move_10_90_ms']:.0f} | {x['lag50_ms']:.0f} | {x['lag90_ms']:.0f} |")
w(f"\nTheory for an EMA with α = 0.3 at {M['filter_lag']['sample_period_ms']:.0f} ms per sample: "
  f"delay ≈ (1 − α)/α samples = {M['filter_lag']['theory_group_delay_ms']:.0f} ms. "
  f"Lag resolution is limited by the ~{M['filter_lag']['sample_period_ms']:.0f} ms logging interval.\n")

w("## Occlusion\n")
w("| Event | No pose for (s) | 'Lost' flagged after (s) | Box moved (mm) | First raw sample off by (mm) | First filtered sample off by (mm) |\n|---|---|---|---|---|---|")
for i, o_ in enumerate(occ, 1):
    w(f"| {i} | {o_['duration_s']:.1f} | {o_['lost_flag_after_s']:.1f} | {o_['moved_mm']:.1f} | {o_['first_raw_err_mm']:.1f} | {o_['first_filt_err_mm']:.1f} |")
w(f"\nThe notes say about {NOTED_COVER_S:.0f} s per cover; the logs show longer gaps, so the measured values are used. "
  "Tracking resumes on the first frame after the tag reappears. The filter does not reset, so after "
  "reacquisition it blends from the pre-occlusion pose (harmless here because the box did not move).\n")

w("## Filter comparison (offline, same raw logs)\n")
w("| Filter | Setting | Jitter 3D RMS (mm) | Lag 50% (ms) | Lag 90% (ms) |\n|---|---|---|---|---|")
w(f"| Raw | — | {raw_j:.2f} | 0 | 0 |")
for r in ema_rows:
    w(f"| EMA | α = {r['alpha']:g}{' (logged)' if r['alpha'] == LOGGED_ALPHA else ''} | {r['jitter_mm']:.2f} | {ms(r['lag50_ms'])} | {ms(r['lag90_ms'])} |")
for r in oe_rows:
    w(f"| One-Euro | min cutoff {r['min_cutoff_hz']:g} Hz, β = {r['beta']:g}{' (recommended)' if r['beta'] == best_beta else ''} | {r['jitter_mm']:.2f} | {ms(r['lag50_ms'])} | {ms(r['lag90_ms'])} |")
w(f"\nOne-Euro with β = {best_beta:g} is as smooth as the logged EMA ({best['jitter_mm']:.2f} vs {target['jitter_mm']:.2f} mm) "
  f"but lags {best['lag50_ms']:.0f} ms instead of {target['lag50_ms']:.0f} ms at the 50% point "
  f"({best['lag90_ms']:.0f} vs {target['lag90_ms']:.0f} ms at 90%). "
  "Parameters were picked on the same recordings, so treat this as indicative.\n")

w("## Orientation filtering (offline, same raw logs)\n")
w(f"Orientation is not filtered live. Here the logged quaternions are filtered offline with a slerp EMA and a slerp "
  f"One-Euro filter (cutoff = {Q_OE_MIN_CUTOFF:g} Hz + β × angular speed in rad/s). Jitter = RMS angle from the mean orientation "
  f"on the stationary run; lag = median over the turns of the rotation run "
  f"({', '.join(f'{x:+.0f}°' for x in M['orientation_filter']['lag_turns_deg'])}; the turn during the tracking loss is left out), "
  f"measured on yaw; rotation error = mean |error| of "
  f"the settled yaw over the 45°/45°/90°/0° stages.\n")
w(f"Raw: SD roll / pitch / yaw {raw_rpy_sd['roll']:.3f} / {raw_rpy_sd['pitch']:.3f} / {raw_rpy_sd['yaw']:.3f}°.\n")
w("| Filter | Setting | Jitter RMS angle (°) | Lag 50% (ms) | Lag 90% (ms) | Rotation error (°) |\n|---|---|---|---|---|---|")
w(f"| Raw | — | {raw_jit_deg:.3f} | 0 | 0 | {M['orientation_filter']['raw_rot_err_deg']:.1f} |")
for r in q_ema_rows:
    w(f"| EMA (slerp) | α = {r['alpha']:g} | {r['jitter_deg']:.3f} | {ms(r['lag50_ms'])} | {ms(r['lag90_ms'])} | {r['rot_err_deg']:.1f} |")
for r in q_oe_rows:
    w(f"| One-Euro (slerp) | β = {r['beta']:g}{' (recommended)' if r['beta'] == q_best['beta'] else ''} | {r['jitter_deg']:.3f} | {ms(r['lag50_ms'])} | {ms(r['lag90_ms'])} | {r['rot_err_deg']:.1f} |")
w(f"\nThe turns were slow hand rotations (seconds long), so these lags are not directly comparable with the fast position steps. "
  f"One-Euro with β = {q_best['beta']:g} gives {q_best['jitter_deg']:.3f}° jitter (EMA α = {LOGGED_ALPHA}: {q_target['jitter_deg']:.3f}°) "
  f"with {q_best['lag50_ms']:.0f} ms instead of {q_target['lag50_ms']:.0f} ms lag at the 50% point. Raw orientation jitter is already "
  f"small ({raw_jit_deg:.2f}°), so orientation filtering mainly matters for a steadier display, not for accuracy.\n")

w("## Accuracy comparison per filter (offline, same raw logs)\n")
w("Each filter runs on the raw logs; accuracy uses the same plateau windows and ground truth as above "
  "(mean |error| over the non-start stages). Position and orientation lag are 50%-point medians.\n")
w("| Filter | Setting | Pos. jitter (mm) | Pos. lag (ms) | Translation error (mm) | Fast-move error (mm) | Orient. jitter (°) | Orient. lag (ms) | Rotation error (°) |\n|---|---|---|---|---|---|---|---|---|")
for r in cmp_rows:
    w(f"| {r['filter']} | {r['setting']} | {r['pos_jitter_mm']:.2f} | {ms(r['pos_lag50_ms'])} | {r['trans_err_mm']:.1f} | "
      f"{r['fast_trans_err_mm']:.1f} | {r['orient_jitter_deg']:.3f} | {ms(r['orient_lag50_ms'])} | {r['rot_err_deg']:.1f} |")
w("\nThe settled-pose errors barely change between filters: they are dominated by placement and scale "
  "(see caveats), not by noise. Filtering buys smoothness at the cost of lag, not accuracy.\n")

w("## Caveats\n")
w(f"- Ground truth was set by hand; return-to-start positions differ by up to {max(tr['return_to_start_spread_mm'], rd['return_to_start_spread_mm']):.0f} mm, which bounds the achievable accuracy check.")
w(f"- The consistent over-reading of moves (scale ≈ {tr['scale_factor']:.2f}) may come from placement or from the tag sizes "
  "entered in software; the printed tag sizes have not been re-measured. A 1% tag-size error gives a 1% position error.")
w("- Rotation: two plateaus were held near 45°; the box may have been adjusted between them. Both are reported.")
w(f"- Logging was ~{M['logging']['stationary']['median_rate_hz']:.0f} Hz on the subscriber side, so lag is measured with ~{M['filter_lag']['sample_period_ms']:.0f} ms resolution, "
  "and it is the filter's lag, not full camera-to-RViz latency.")
w("- 'Lost' is only flagged after ~2 s, so shorter dropouts appear only as timestamp gaps.")
(OUT / "results.md").write_text("\n".join(L) + "\n")


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


(OUT / "metrics.json").write_text(json.dumps(_clean(M), indent=2))
print((OUT / "results.md").read_text())
print(f"Figures and tables written to {OUT}")
