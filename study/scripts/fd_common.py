"""Shared feature extraction + detector family + event machinery.

Used by sisfall_study.py (200 Hz) and univrfall_study.py (100 Hz) so the
features and detectors are exactly identical across datasets (transfer
experiments depend on this).

Units at the interface: acc in g, gyro in rad/s, time in seconds.

Feature vector (8 columns, first two are the original Posture Perfector pair):
  0 f_range   p90 - p10 of |acc| in the window              ("tremor")
  1 f_speed   causal moving-average of |gyro| at window end ("speed")
  2 amag_min  min |acc| in window        (free-fall indicator)
  3 amag_max  max |acc| in window
  4 amag_std  std of |acc| in window
  5 jerk      mean |d|acc|/dt| in window [g/s]
  6 tilt      angle between mean acc vector over first vs last third [rad]
  7 gyro_max  max |gyro| in window
"""
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = ["f_range", "f_speed", "amag_min", "amag_max",
                 "amag_std", "jerk", "tilt", "gyro_max"]
DETECTOR_NAMES = ["rate threshold", "linear 2f", "logistic 2f",
                  "linear 8f", "logistic 8f"]


def features8(acc, gyr, fs, win, stride, ma_n):
    """Causal sliding-window features. Returns None if the trial is too short.

    acc: (n,3) in g; gyr: (n,3) in rad/s.
    """
    amag = np.linalg.norm(acc, axis=1).astype(np.float64)
    gmag = np.linalg.norm(gyr, axis=1).astype(np.float64)
    n = len(amag)
    if n < win + ma_n + 2:
        return None
    gma = np.convolve(gmag, np.ones(ma_n) / ma_n)[:n]        # causal MA

    ends = np.arange(win - 1, n, stride)
    sw = np.lib.stride_tricks.sliding_window_view(amag, win)[ends - (win - 1)]
    p90 = np.percentile(sw, 90, axis=1)
    p10 = np.percentile(sw, 10, axis=1)
    f_range = p90 - p10
    f_speed = gma[ends]
    amin, amax, astd = sw.min(1), sw.max(1), sw.std(1)

    dj = np.abs(np.diff(amag, prepend=amag[0]))
    cj = np.concatenate(([0.0], np.cumsum(dj)))
    jerk = (cj[ends + 1] - cj[ends - win + 2]) / (win - 1) * fs

    third = max(win // 3, 2)
    C = np.vstack([np.zeros(3), np.cumsum(acc.astype(np.float64), axis=0)])
    i0 = ends - win + 1
    v0 = (C[i0 + third] - C[i0]) / third                     # first third mean
    v1 = (C[ends + 1] - C[ends + 1 - third]) / third         # last third mean
    cos = (v0 * v1).sum(1) / (np.linalg.norm(v0, axis=1) *
                              np.linalg.norm(v1, axis=1) + 1e-12)
    tilt = np.arccos(np.clip(cos, -1.0, 1.0))

    swg = np.lib.stride_tricks.sliding_window_view(gmag, win)[ends - (win - 1)]
    gmax = swg.max(1)

    F = np.stack([f_range, f_speed, amin, amax, astd, jerk, tilt, gmax],
                 axis=1).astype(np.float32)
    times = (ends + 1) / fs
    return {"t": times, "F": F, "amag": amag, "dur": n / fs}


def fit_detectors(X, y):
    """X: (n,8) feature rows, y: 0/1. Returns (score_fns, models)."""
    X = np.asarray(X, dtype=np.float64)
    lin2 = LinearRegression().fit(X[:, :2], y)
    lin8 = LinearRegression().fit(X, y)
    log2 = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=2000, class_weight="balanced")).fit(X[:, :2], y)
    log8 = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=2000, class_weight="balanced")).fit(X, y)
    models = {"linear 2f": lin2, "logistic 2f": log2,
              "linear 8f": lin8, "logistic 8f": log8}
    return score_fns(models), models


def score_fns(models):
    """Scoring callables (on float64 copies, avoids float32 overflow)."""
    lin2, log2 = models["linear 2f"], models["logistic 2f"]
    lin8, log8 = models["linear 8f"], models["logistic 8f"]

    def _f64(F):
        return np.asarray(F, dtype=np.float64)

    return {
        "rate threshold": lambda F: _f64(F)[:, 1],
        "linear 2f":   lambda F: _f64(F)[:, :2] @ lin2.coef_ + lin2.intercept_,
        "logistic 2f": lambda F: log2.predict_proba(_f64(F)[:, :2])[:, 1],
        "linear 8f":   lambda F: _f64(F) @ lin8.coef_ + lin8.intercept_,
        "logistic 8f": lambda F: log8.predict_proba(_f64(F))[:, 1],
    }


def alarm_events(times, scores, thr, latch):
    """Group supra-threshold samples into alarm events.

    Matches the device's retriggerable latch: a new event starts when the gap
    since the previous supra-threshold sample exceeds `latch` seconds.
    """
    idx = np.flatnonzero(scores > thr)
    if idx.size == 0:
        return np.empty(0)
    t = times[idx]
    keep = np.concatenate(([True], np.diff(t) > latch))
    return t[keep]


def threshold_grid(train_scores, n_coarse=60, n_fine=90):
    """Quantile grid of training scores, dense near the top where the
    false-alarm knee lives."""
    q = np.concatenate([np.linspace(0.50, 0.99, n_coarse),
                        1.0 - np.logspace(-5, -2, n_fine)])
    return np.unique(np.quantile(np.asarray(train_scores, dtype=np.float64),
                                 np.sort(q)))


def ops_point(cv, fa_target, sens_key="sens"):
    ok = [c for c in cv if c["fa_per_hr"] <= fa_target
          and c.get("lead_med") is not None]
    return max(ok, key=lambda c: c[sens_key]) if ok else None
