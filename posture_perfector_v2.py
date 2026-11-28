#!/usr/bin/env python3
"""Posture Perfector v2 safety system.

Operationalizes the findings of the evaluation paper (study/paper/paper.tex)
in a redesigned safety layer, WITHOUT touching the original simulation file.
The original module is loaded read-only via importlib (pattern from
study/scripts/sim_study.py:32-39) and only its physics/constants are reused.

Paper finding -> v2 mechanism
  * event metrics, not accuracy  -> threshold calibrated on validation runs
                                    to <=5 FA/h (no hard-coded 0.55)
  * 2-feature poverty            -> 6 causal features from the angle channel
  * RAW_WIN 150->50 cuts latency -> 50-sample primary horizon + 150-sample
                                    context feature
  * rate threshold most portable -> learning-free rate guard ORed with score
  * balanced logistic failed FA  -> stay with LinearRegression
  * zero-padding incident        -> sensor-validity guard (NaN / zero /
                                    frozen window -> fault + fail-safe release)
  * device semantics             -> 0.5 s retriggerable latch, instant F=0

Seed hygiene (3 disjoint tiers, no double-dipping):
  train      seeds [11, 42, 77]            (original scenario mix)
  validation seeds +2000, 300 normal + 30 flail per seed  (calibration only)
  test       seeds +1000, 120 normal + 20 flail per seed  (frozen thresholds,
             byte-identical to the paper's 420 held-out runs; touched once)

Outputs: study/results/sim_v2_results.json,
         study/figures/sim_v2_comparison.png,
         study/models/sim_v2_detector.pkl
"""
import importlib.util
import json
import math
import pickle
import time
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).resolve().parent
STUDY = HERE / "study"
SIM_PATH = HERE / "posture_perfector_simulation.py"

spec = importlib.util.spec_from_file_location("pp_sim", SIM_PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)            # defines constants + run_system etc.

DT = mod.dt                             # 1 ms
STEPS = mod.steps                       # 4000
RAW_WIN = 150                           # v1 feature window (context in v2)
FILTER_N = mod.FILTER_N                 # 25-sample moving average
VEL_WIN = mod.VEL_WIN                   # 50-sample slope for velocity
PRIMARY_WIN = 50                        # v2 short-horizon window
LATCH = mod.FLAIL_LATCH                 # 0.5 s retriggerable latch
V1_THRESH = mod.FLAIL_THRESH            # 0.55, the original hard-coded value
EVENT_WINDOW = 1.0                      # alarm within [onset, onset+1 s] counts
FA_TARGET = 5.0                         # false alarms per hour budget
RATE_FLOOR = 1.0                        # rad/s, ~3x the idle noise floor

TRAIN_SEEDS = [11, 42, 77]
VAL_OFFSET, TEST_OFFSET = 2000, 1000

FEATURE_NAMES = ["f_speed", "f_range50", "f_range150",
                 "f_vmax50", "f_acc", "f_mav"]
V1_COLS = (2, 0)                        # F6 columns -> v1 [f_range, f_speed]


# --------------------------------------------------------------------------
# Physics capture: the loop below is ported verbatim from the original
# run_system (original file lines 74-184), with the detector math removed.
# Only np.random.normal (every step) and np.random.randn (tremor steps)
# consume RNG there, and the detector consumed none, so trajectories are
# bitwise identical to the original under the same seed.  Devices stay off
# (as in sim_study._capture).  `viol[i]` is |omega|>2 evaluated at the same
# point in the loop as the original label_q.append (pre physics update).
# --------------------------------------------------------------------------
def capture_run(theta_target, duration, start_time=0.5,
                kp=25.0, kd=6.0, tau_max=8.0,
                tremor_amp=0.0, tremor_freq=12.0, run_label=0):
    theta = 0.0
    omega = 0.0
    t = 0.0
    measured_arr = np.empty(STEPS)
    viol = np.zeros(STEPS, dtype=np.int8)
    for i in range(STEPS):
        s = (t - start_time) / duration
        if s < 0.0:
            s = 0.0
        if s > 1.0:
            s = 1.0
        target = theta_target * s
        target_vel = theta_target / duration if 0.0 < s < 1.0 else 0.0

        measured = theta + np.random.normal(0, mod.NOISE_STD)
        measured_arr[i] = measured
        viol[i] = 1 if abs(omega) > 2.0 else 0

        muscle = kp * (target - theta) + kd * (target_vel - omega)
        if tremor_amp > 0.0:
            muscle += tremor_amp * np.sin(2 * np.pi * tremor_freq * t
                                          + 3.0 * np.random.randn())
        muscle = max(-tau_max, min(tau_max, muscle))

        alpha = (muscle - mod.b * omega) / mod.inertia      # device = 0
        omega += alpha * DT
        theta += omega * DT
        t += DT
    return {"measured": measured_arr, "viol": viol,
            "run_label": run_label, "duration": STEPS * DT}


# --------------------------------------------------------------------------
# Vectorized offline twin of the v2 feature chain (pattern: fd_common.features8).
# All features causal; derivatives only on the filtered signal (raw diffs at
# 1 kHz under N(0, 0.02) noise are noise-dominated).
#   m[t] = 25-sample moving average      (== original ftheta once warm)
#   v[t] = (m[t] - m[t-49]) / (49 dt)    (== original fomega once warm)
# F6 columns (valid from sample index RAW_WIN-1 = 149):
#   0 f_speed    |v[t]|                        (v1 feature)
#   1 f_range50  p90-p10 of raw last 50        (short horizon -> latency)
#   2 f_range150 p90-p10 of raw last 150       (v1 feature, context)
#   3 f_vmax50   max |v| over last 50
#   4 f_acc      |v[t]-v[t-25]| / (25 dt)      (filtered accel proxy)
#   5 f_mav      mean |dm| over last 50 / dt   (rectified velocity)
# F6[:, V1_COLS] reproduces the exact v1 feature pair.
# --------------------------------------------------------------------------
def compute_features_v2(measured):
    x = np.asarray(measured, dtype=np.float64)
    n = len(x)
    if n < RAW_WIN:
        return None
    swv = np.lib.stride_tricks.sliding_window_view

    m = np.zeros(n)
    m[FILTER_N - 1:] = swv(x, FILTER_N).mean(axis=1)

    k = VEL_WIN - 1                                  # 49
    v = np.zeros(n)
    i0 = FILTER_N - 1 + k                            # 73: first full-MA slope
    v[i0:] = (m[i0:] - m[i0 - k:n - k]) / (k * DT)

    ends = np.arange(RAW_WIN - 1, n)

    p = np.percentile(swv(x, PRIMARY_WIN)[ends - (PRIMARY_WIN - 1)],
                      [10, 90], axis=1)
    f_range50 = p[1] - p[0]
    p = np.percentile(swv(x, RAW_WIN)[ends - (RAW_WIN - 1)], [10, 90], axis=1)
    f_range150 = p[1] - p[0]

    f_speed = np.abs(v[ends])
    av = np.zeros(n)
    av[i0:] = np.abs(v[i0:])
    f_vmax50 = swv(av, PRIMARY_WIN)[ends - (PRIMARY_WIN - 1)].max(axis=1)
    f_acc = np.abs(v[ends] - v[ends - FILTER_N]) / (FILTER_N * DT)

    adm = np.zeros(n)
    adm[FILTER_N:] = np.abs(np.diff(m[FILTER_N - 1:]))
    f_mav = swv(adm, PRIMARY_WIN)[ends - (PRIMARY_WIN - 1)].mean(axis=1) / DT

    F6 = np.stack([f_speed, f_range50, f_range150, f_vmax50, f_acc, f_mav],
                  axis=1)
    times = (ends + 1) * DT            # same convention as sim_study._capture
    return {"times": times, "F6": F6, "F2": F6[:, V1_COLS]}


# --------------------------------------------------------------------------
# Training rows with the ORIGINAL labeling semantics: instant label is
# run_label where |omega|>2 (pre-update omega), rows every 20th step once the
# 150-sample window is full, kept only if the whole 150-sample label window
# is unanimous (the original ambiguity rule).  v1 and v2 therefore train on
# identical windows (X2 = X6[:, V1_COLS]).
# --------------------------------------------------------------------------
def rows_from_stream(stream):
    fv = compute_features_v2(stream["measured"])
    inst = stream["viol"].astype(np.int64) * stream["run_label"]
    c = np.concatenate(([0], np.cumsum(inst)))
    X6, y = [], []
    for j, i in enumerate(range(RAW_WIN - 1, len(inst))):
        if i % 20 != 0:
            continue
        ssum = c[i + 1] - c[i + 1 - RAW_WIN]
        if ssum == 0:
            lab = 0
        elif ssum == RAW_WIN:
            lab = 1
        else:
            continue                                  # ambiguous window
        X6.append(fv["F6"][j])
        y.append(lab)
    return np.array(X6), np.array(y, dtype=np.float64)


# --------------------------------------------------------------------------
# Scenario generators: verbatim parameter-draw ports of
# sim_study.gen_training_rows / gen_test_runs (identical np.random call
# order), but capturing raw streams instead of 2-feature rows.
# --------------------------------------------------------------------------
def gen_training_streams(seed, loops=2, n_back_flail=8, n_fwd_flail=4):
    np.random.seed(seed)
    out = []
    for _ in range(loops):
        out.append(capture_run(0.0, 1.0, start_time=0.0, kp=4.0, kd=1.5,
                               tau_max=3.0, run_label=0))                # idle
        a = -np.random.uniform(0.8, 1.5); d = np.random.uniform(1.5, 3.0)
        out.append(capture_run(a, d, run_label=0))
        a = +np.random.uniform(0.8, 1.5); d = np.random.uniform(1.5, 3.0)
        out.append(capture_run(a, d, run_label=0))
        out.append(capture_run(+1.8, 0.35, kp=80.0, kd=8.0, tau_max=25.0,
                               run_label=0))               # fast_forward_reach
        a = -np.random.uniform(1.4, 2.0); d = np.random.uniform(0.3, 0.5)
        out.append(capture_run(a, d, kp=80.0, kd=8.0, tau_max=25.0,
                               run_label=0))
        a = np.random.choice([-1, 1]) * np.random.uniform(1.0, 1.6)
        d = np.random.uniform(0.7, 1.2)
        out.append(capture_run(a, d, kp=40.0, kd=7.0, tau_max=12.0,
                               run_label=0))
        a = np.random.choice([-1, 1]) * np.random.uniform(0.6, 1.0)
        d = np.random.uniform(1.5, 2.5)
        out.append(capture_run(a, d, kp=15.0, kd=4.0, tau_max=5.0,
                               tremor_amp=1.0, tremor_freq=10.0, run_label=0))
        a = +np.random.uniform(0.8, 1.2); d = np.random.uniform(0.8, 1.4)
        st = np.random.uniform(0.3, 1.0)
        out.append(capture_run(a, d, start_time=st, run_label=0))
    for _ in range(n_back_flail):
        a = -np.random.uniform(1.8, 2.6); d = np.random.uniform(0.2, 0.35)
        kp = np.random.uniform(100, 140); amp = np.random.uniform(4, 8)
        out.append(capture_run(a, d, kp=kp, kd=8.0, tau_max=40.0,
                               tremor_amp=amp, tremor_freq=14.0, run_label=1))
    for _ in range(n_fwd_flail):
        a = +np.random.uniform(1.8, 2.4); d = np.random.uniform(0.2, 0.35)
        kp = np.random.uniform(100, 140); amp = np.random.uniform(4, 8)
        fq = np.random.uniform(11, 16)
        out.append(capture_run(a, d, kp=kp, kd=8.0, tau_max=40.0,
                               tremor_amp=amp, tremor_freq=fq, run_label=1))
    return out


def gen_eval_streams(seed, n_normal=120, n_flail=20, keep_measured=False):
    """Held-out runs; with (seed+1000, 120, 20) the parameter draws and noise
    are byte-identical to sim_study.gen_test_runs."""
    np.random.seed(seed)
    runs = []

    def finish(stream, label, onset):
        fv = compute_features_v2(stream["measured"])
        r = {"times": fv["times"], "F6": fv["F6"], "label": label,
             "onset": onset, "duration": stream["duration"]}
        if keep_measured:
            r["measured"] = stream["measured"]
        runs.append(r)

    for k in range(n_normal):
        kind = k % 5
        start = float(np.random.uniform(0.3, 1.0))
        if kind == 0:      # idle
            finish(capture_run(0.0, 1.0, start_time=0.0, kp=4.0, kd=1.5,
                               tau_max=3.0), 0, None)
        elif kind == 1:    # slow everyday rotation (slightly wider than train)
            a = np.random.choice([-1, 1]) * np.random.uniform(0.7, 1.7)
            d = np.random.uniform(1.3, 3.2)
            finish(capture_run(a, d, start_time=start), 0, None)
        elif kind == 2:    # fast deliberate reach -- hard negative, OOD-fast
            a = np.random.choice([-1, 1]) * np.random.uniform(1.5, 2.1)
            d = np.random.uniform(0.25, 0.45)
            kp = np.random.uniform(60, 100)
            finish(capture_run(a, d, start_time=start, kp=kp, kd=8.0,
                               tau_max=28.0), 0, None)
        elif kind == 3:    # medium motion
            a = np.random.choice([-1, 1]) * np.random.uniform(0.9, 1.7)
            d = np.random.uniform(0.6, 1.3)
            finish(capture_run(a, d, start_time=start, kp=40.0, kd=7.0,
                               tau_max=14.0), 0, None)
        else:              # shaky-but-slow user, tremor stronger than train
            a = np.random.choice([-1, 1]) * np.random.uniform(0.5, 1.1)
            d = np.random.uniform(1.4, 2.6)
            amp = np.random.uniform(0.8, 1.6)
            fq = np.random.uniform(8, 12)
            finish(capture_run(a, d, start_time=start, kp=15.0, kd=4.0,
                               tau_max=5.0, tremor_amp=amp, tremor_freq=fq),
                   0, None)
    for k in range(n_flail):
        start = float(np.random.uniform(0.3, 1.2))
        sign = -1 if k % 3 else +1                    # both directions
        a = sign * np.random.uniform(1.7, 2.7)
        d = np.random.uniform(0.15, 0.4)
        kp = np.random.uniform(85, 160)               # OOD range
        amp = np.random.uniform(3, 9)
        fq = np.random.uniform(10, 17)
        finish(capture_run(a, d, start_time=start, kp=kp, kd=8.0,
                           tau_max=42.0, tremor_amp=amp, tremor_freq=fq),
               1, start)
    return runs


# --------------------------------------------------------------------------
# Streaming detector (the deployable artifact).  Per-sample order:
#   1. sensor-validity guard on the last 50 raw inputs (never flushed):
#      non-finite / all-zero / frozen window -> fault: flush the feature
#      pipeline, fail-safe release, score=NaN, alarm=False
#   2. filter chain (25-sample MA -> 50-sample slope)
#   3. 6-feature linear score, alarm = score>thr_model OR f_speed>thr_rate
#   4. 0.5 s retriggerable latch (same semantics as the original device)
# Warm-up: 150 valid samples before the first score (also after fault
# recovery: the guard flush costs ~150 ms of re-warm-up by design).
# --------------------------------------------------------------------------
class Step:
    __slots__ = ("score", "alarm", "flailing", "fault", "release", "features",
                 "fomega")

    def __init__(self, score, alarm, flailing, fault, release, features,
                 fomega):
        self.score = score
        self.alarm = alarm
        self.flailing = flailing
        self.fault = fault
        self.release = release
        self.features = features
        self.fomega = fomega


class SafetyDetectorV2:
    def __init__(self, coef=None, intercept=0.0,
                 thr_model=math.inf, thr_rate=math.inf):
        self.coef = (np.zeros(len(FEATURE_NAMES)) if coef is None
                     else np.asarray(coef, dtype=np.float64))
        self.intercept = float(intercept)
        self.thr_model = float(thr_model)
        self.thr_rate = float(thr_rate)
        self.reset()

    # ---------------- state ----------------
    def reset(self):
        self.guard_q = deque(maxlen=PRIMARY_WIN)   # raw inputs, NEVER flushed
        self._flush()
        self.flail_timer = 0.0

    def _flush(self):
        self.raw_q = deque(maxlen=RAW_WIN)
        self.ma_q = deque(maxlen=FILTER_N)
        self.filt_q = deque(maxlen=VEL_WIN)
        self.m_q = deque(maxlen=PRIMARY_WIN + 1)   # m history for f_mav
        self.v_q = deque(maxlen=PRIMARY_WIN)       # v history for f_vmax50
        self.v_hist = deque(maxlen=FILTER_N + 1)   # v history for f_acc

    # ---------------- training / calibration ----------------
    def fit(self, X6, y):
        lin = LinearRegression().fit(np.asarray(X6, dtype=np.float64), y)
        self.coef = lin.coef_.astype(np.float64)
        self.intercept = float(lin.intercept_)
        return self

    def calibrate(self, thr_model, thr_rate):
        self.thr_model = float(thr_model)
        self.thr_rate = float(thr_rate)
        return self

    def score_offline(self, F6):
        with np.errstate(all="ignore"):     # macOS Accelerate FP-flag noise
            return (np.asarray(F6, dtype=np.float64) @ self.coef
                    + self.intercept)

    def alarm_offline(self, F6):
        F6 = np.asarray(F6, dtype=np.float64)
        return ((self.score_offline(F6) > self.thr_model) |
                (F6[:, 0] > self.thr_rate))

    # ---------------- persistence ----------------
    def save(self, path):
        blob = {"coef": self.coef.tolist(), "intercept": self.intercept,
                "thr_model": self.thr_model, "thr_rate": self.thr_rate,
                "config": {"feature_names": FEATURE_NAMES, "dt": DT,
                           "raw_win": RAW_WIN, "primary_win": PRIMARY_WIN,
                           "filter_n": FILTER_N, "vel_win": VEL_WIN,
                           "latch_s": LATCH}}
        with open(path, "wb") as f:
            pickle.dump(blob, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            blob = pickle.load(f)
        return cls(blob["coef"], blob["intercept"],
                   blob["thr_model"], blob["thr_rate"])

    # ---------------- per-sample update ----------------
    def update(self, measured):
        self.guard_q.append(measured)
        g = np.array(self.guard_q, dtype=np.float64)
        # Fault if: any non-finite sample (1 ms), >=3 consecutive exact zeros
        # (zero-padding packets; impossible under continuous sensor noise;
        # 3 ms), or a frozen 50-sample window (stuck-at value; 50 ms).
        fault = (not np.isfinite(g).all()) or \
                (len(g) >= 3 and bool(np.all(g[-3:] == 0.0))) or \
                (len(g) == PRIMARY_WIN and np.ptp(g) == 0.0)
        if fault:
            self._flush()
            self.flail_timer = 0.0
            return Step(float("nan"), False, False, True, True, None, 0.0)

        self.raw_q.append(measured)
        self.ma_q.append(measured)
        m = float(np.mean(np.array(self.ma_q, dtype=np.float64)))
        self.filt_q.append(m)
        self.m_q.append(m)
        fomega = 0.0
        if len(self.filt_q) == VEL_WIN:
            fomega = (self.filt_q[-1] - self.filt_q[0]) / ((VEL_WIN - 1) * DT)
            self.v_q.append(fomega)
            self.v_hist.append(fomega)

        score, alarm, feats = float("nan"), False, None
        if len(self.raw_q) == RAW_WIN:
            raw = np.array(self.raw_q, dtype=np.float64)
            p10_50, p90_50 = np.percentile(raw[-PRIMARY_WIN:], [10, 90])
            p10, p90 = np.percentile(raw, [10, 90])
            varr = np.array(self.v_q, dtype=np.float64)
            marr = np.array(self.m_q, dtype=np.float64)
            feats = np.array([
                abs(fomega),                                   # f_speed
                p90_50 - p10_50,                               # f_range50
                p90 - p10,                                     # f_range150
                np.abs(varr).max(),                            # f_vmax50
                abs(fomega - self.v_hist[0]) / (FILTER_N * DT),  # f_acc
                float(np.mean(np.abs(np.diff(marr)))) / DT,    # f_mav
            ])
            score = float(feats @ self.coef + self.intercept)
            alarm = (score > self.thr_model) or (feats[0] > self.thr_rate)

        if alarm:
            self.flail_timer = LATCH
        self.flail_timer = max(0.0, self.flail_timer - DT)
        flailing = self.flail_timer > 0.0
        return Step(score, alarm, flailing, False, flailing, feats, fomega)


# --------------------------------------------------------------------------
# Closed-loop simulation with the v2 detector inline.  Physics, sensing
# chain and device gating ported verbatim from the original run_system
# (original lines 74-184); the only changes are (a) det.update(measured)
# replaces flail_score + the inline latch, and (b) fault forces release.
# H carries all original keys (so mod.plot_scenario works) plus
# "measured" and "fault".
# --------------------------------------------------------------------------
def run_system_v2(theta_target, duration, start_time=0.5,
                  kp=25.0, kd=6.0, tau_max=8.0,
                  tremor_amp=0.0, tremor_freq=12.0,
                  device_on=False, stretcher_on=False, detector=None):
    det = detector if detector is not None else SafetyDetectorV2()
    det.reset()
    theta = 0.0; omega = 0.0
    x_sh = 0.0; v_sh = 0.0
    F = 0.0
    t = 0.0

    ma_q = deque(maxlen=FILTER_N)
    filt_q = deque(maxlen=VEL_WIN)

    H = {k: [] for k in ["t", "theta", "omega", "target", "x_sh", "F",
                         "muscle", "device", "ftheta", "fomega",
                         "score", "stretch_on", "resist_on",
                         "measured", "fault"]}

    for i in range(STEPS):
        s = (t - start_time) / duration
        if s < 0.0: s = 0.0
        if s > 1.0: s = 1.0
        target = theta_target * s
        target_vel = theta_target / duration if 0.0 < s < 1.0 else 0.0

        measured = theta + np.random.normal(0, mod.NOISE_STD)
        ma_q.append(measured)
        ftheta = sum(ma_q) / len(ma_q)
        filt_q.append(ftheta)
        if len(filt_q) > 1:
            fomega = (filt_q[-1] - filt_q[0]) / ((len(filt_q) - 1) * DT)
        else:
            fomega = 0.0

        step = det.update(measured)
        release = step.release                      # flail latch OR fault

        resist_active = device_on and not release
        device = mod.device_torque(ftheta, fomega) if resist_active else 0.0

        stretch_active = (stretcher_on and not release
                          and not mod.tear_risk(fomega))
        if stretch_active:
            F = min(F + (mod.F_MAX / mod.RAMP_TIME) * DT, mod.F_MAX)
        else:
            F = 0.0                                 # instant release

        muscle = kp * (target - theta) + kd * (target_vel - omega)
        if tremor_amp > 0.0:
            muscle += tremor_amp * np.sin(2 * np.pi * tremor_freq * t
                                          + 3.0 * np.random.randn())
        muscle = max(-tau_max, min(tau_max, muscle))

        alpha = (muscle + device - mod.b * omega) / mod.inertia
        omega += alpha * DT
        theta += omega * DT

        a_sh = (F - mod.K_SH * x_sh - mod.B_SH * v_sh) / mod.M_SH
        v_sh += a_sh * DT
        x_sh += v_sh * DT
        t += DT

        for k, v in [("t", t), ("theta", theta), ("omega", omega),
                     ("target", target), ("x_sh", x_sh), ("F", F),
                     ("muscle", muscle), ("device", device),
                     ("ftheta", ftheta), ("fomega", fomega),
                     ("score", step.score),
                     ("stretch_on", 1.0 if stretch_active else 0.0),
                     ("resist_on", 1.0 if resist_active else 0.0),
                     ("measured", measured),
                     ("fault", 1.0 if step.fault else 0.0)]:
            H[k].append(v)
    return H


# --------------------------------------------------------------------------
# Event machinery (sim_study semantics, self-contained)
# --------------------------------------------------------------------------
def lin_score(F, coef, intercept):
    """v1-style linear score; errstate silences macOS Accelerate FP-flag
    noise (and NaN features during fault tests propagate silently)."""
    with np.errstate(all="ignore"):
        return np.asarray(F, dtype=np.float64) @ coef + intercept


def alarm_events(times, scores, thr):
    """Group supra-threshold samples into events via the retriggerable
    0.5 s latch (vectorized; same semantics as sim_study.alarm_events)."""
    with np.errstate(invalid="ignore"):
        idx = np.flatnonzero(np.asarray(scores) > thr)
    if idx.size == 0:
        return np.empty(0)
    t = np.asarray(times)[idx]
    keep = np.concatenate(([True], np.diff(t) > LATCH))
    return t[keep]


def evaluate(runs, score_arrays, thr):
    fa, normal_time = 0, 0.0
    hits, latencies, n_flail = 0, [], 0
    for r, sc in zip(runs, score_arrays):
        ev = alarm_events(r["times"], sc, thr)
        if r["label"] == 0:
            fa += len(ev)
            normal_time += r["duration"]
        else:
            n_flail += 1
            good = [t for t in ev
                    if r["onset"] <= t <= r["onset"] + EVENT_WINDOW]
            if good:
                hits += 1
                latencies.append(good[0] - r["onset"])
    fa_per_hr = fa / (normal_time / 3600.0) if normal_time else float("nan")
    sens = hits / n_flail if n_flail else float("nan")
    return fa_per_hr, sens, latencies


def curve(runs, score_arrays, thresholds):
    out = []
    for thr in thresholds:
        fa, sens, lat = evaluate(runs, score_arrays, thr)
        out.append({"thr": float(thr), "fa_per_hr": float(fa),
                    "sens": float(sens),
                    "lat_med": float(np.median(lat)) if lat else None,
                    "lat_p90": float(np.percentile(lat, 90)) if lat else None})
    return out


def pick_op(cv, fa_target=FA_TARGET):
    ok = [c for c in cv if c["fa_per_hr"] <= fa_target
          and c["lat_med"] is not None]
    if not ok:
        return None
    return max(ok, key=lambda c: (c["sens"], -(c["lat_med"] or 9)))


def op_at(runs, score_arrays, thr):
    fa, sens, lat = evaluate(runs, score_arrays, thr)
    return {"thr": float(thr), "fa_per_hr": float(fa), "sens": float(sens),
            "lat_med": float(np.median(lat)) if lat else None,
            "lat_p90": float(np.percentile(lat, 90)) if lat else None}


# --------------------------------------------------------------------------
# Fault injection: 1 s dropouts (zeros / NaNs / frozen value) injected
# mid-run into captured normal runs.  v1 scores the corrupted stream
# silently (we count its spurious alarm events); v2 must flag the fault
# within ~50 ms, fail-safe release, and raise zero flail alarms during it.
# --------------------------------------------------------------------------
FAULT_T0, FAULT_T1 = 2.0, 3.0           # fault interval [s]


def inject(measured, ftype):
    x = measured.copy()
    a, b2 = int(FAULT_T0 / DT), int(FAULT_T1 / DT)
    if ftype == "zero":
        x[a:b2] = 0.0
    elif ftype == "nan":
        x[a:b2] = np.nan
    elif ftype == "frozen":
        x[a:b2] = x[a - 1]
    return x


def fault_injection_test(fault_streams, det, v1_coef, v1_intercept, thr_v1):
    """fault_streams: list of measured arrays from captured normal runs."""
    results = {}
    example = None
    for ftype in ["zero", "nan", "frozen"]:
        flags, lat_ms, v2_alarms, v1_alarms, released = 0, [], 0, 0, 0
        for mi, meas in enumerate(fault_streams):
            x = inject(meas, ftype)
            # ---- v1 offline on the corrupted stream (no validity checks) --
            with np.errstate(invalid="ignore"):
                fv = compute_features_v2(x)
            s1 = lin_score(fv["F2"], v1_coef, v1_intercept)
            ev1 = alarm_events(fv["times"], s1, thr_v1)
            v1_alarms += sum(1 for t in ev1 if FAULT_T0 <= t <= FAULT_T1 + 0.2)
            # ---- v2 streaming -------------------------------------------
            det.reset()
            first_fault, any_alarm, rel_all = None, False, True
            fault_trace = []
            for i in range(len(x)):
                st = det.update(x[i])
                tnow = (i + 1) * DT
                fault_trace.append(1.0 if st.fault else 0.0)
                if FAULT_T0 <= tnow <= FAULT_T1:
                    if st.fault and first_fault is None:
                        first_fault = tnow
                    if st.alarm:
                        any_alarm = True
                    if not st.release and first_fault is not None:
                        rel_all = False
            if first_fault is not None:
                flags += 1
                lat_ms.append(1000.0 * (first_fault - FAULT_T0))
            if any_alarm:
                v2_alarms += 1
            if rel_all and first_fault is not None:
                released += 1
            if ftype == "zero" and mi == 0:
                example = {"measured": x.tolist(),
                           "v1_score_times": fv["times"].tolist(),
                           "v1_score": np.nan_to_num(s1, nan=0.0).tolist(),
                           "v2_fault": fault_trace}
        n = len(fault_streams)
        results[ftype] = {
            "n_runs": n, "flag_rate": flags / n,
            "detect_latency_ms_med": float(np.median(lat_ms)) if lat_ms else None,
            "detect_latency_ms_max": float(np.max(lat_ms)) if lat_ms else None,
            "v2_runs_with_alarm_during_fault": v2_alarms,
            "v2_runs_released_throughout_fault": released,
            "v1_spurious_alarm_events": v1_alarms,
        }
    return results, example


# --------------------------------------------------------------------------
# Gates (build-order checks; all run inside main and asserted)
# --------------------------------------------------------------------------
def gate_f2_parity(seed=12345):
    """Offline F2 must match the original run_system feature stream
    (recorded via a passive model, sim_study.FeatureRecorder pattern)."""
    class Rec:
        def __init__(self): self.rows = []
        def predict(self, X):
            self.rows.append((float(X[0][0]), float(X[0][1])))
            return np.array([0.0])

    kw = dict(kp=120.0, kd=8.0, tau_max=40.0, tremor_amp=6.0,
              tremor_freq=14.0)
    rec = Rec()
    np.random.seed(seed)
    mod.run_system(-2.2, 0.25, model=rec, **kw)
    np.random.seed(seed)
    cap = capture_run(-2.2, 0.25, **kw)
    F2 = compute_features_v2(cap["measured"])["F2"]
    ref = np.array(rec.rows)
    assert F2.shape == ref.shape, (F2.shape, ref.shape)
    return float(np.max(np.abs(F2 - ref)))


def gate_streaming_parity(seed=54321):
    """Streaming detector features/score must match the vectorized twin."""
    np.random.seed(seed)
    cap = capture_run(-2.2, 0.25, kp=120.0, kd=8.0, tau_max=40.0,
                      tremor_amp=6.0, tremor_freq=14.0)
    fv = compute_features_v2(cap["measured"])
    det = SafetyDetectorV2(coef=np.arange(1, 7, dtype=float), intercept=0.1)
    rows, scores = [], []
    for xi in cap["measured"]:
        st = det.update(xi)
        if st.features is not None:
            rows.append(st.features)
            scores.append(st.score)
    rows = np.array(rows)
    d_feat = float(np.max(np.abs(rows - fv["F6"])))
    d_score = float(np.max(np.abs(np.array(scores)
                                  - det.score_offline(fv["F6"]))))
    return d_feat, d_score


# --------------------------------------------------------------------------
# Calibration on validation runs
# --------------------------------------------------------------------------
def threshold_grid(scores, n_coarse=60, n_fine=90):
    q = np.concatenate([np.linspace(0.50, 0.99, n_coarse),
                        1.0 - np.logspace(-5, -2, n_fine)])
    return np.unique(np.quantile(np.asarray(scores, dtype=np.float64),
                                 np.sort(q)))


def calibrate_v2(val_runs, sv2, rate):
    """First thr_rate (zero rate-only FA on validation, floor RATE_FLOOR),
    then sweep thr_model for max sensitivity s.t. combined FA <= budget."""
    max_rate = max(r_arr.max() for r, r_arr in zip(val_runs, rate)
                   if r["label"] == 0)
    thr_rate = max(RATE_FLOOR, 1.02 * float(max_rate))

    grid = threshold_grid(np.concatenate(sv2))
    cal_curve = []
    for thr in grid:
        combined = [((s > thr) | (ra > thr_rate)).astype(np.float64)
                    for s, ra in zip(sv2, rate)]
        fa, sens, lat = evaluate(val_runs, combined, 0.5)
        cal_curve.append({"thr": float(thr), "fa_per_hr": float(fa),
                          "sens": float(sens),
                          "lat_med": float(np.median(lat)) if lat else None,
                          "lat_p90": float(np.percentile(lat, 90)) if lat else None})
    op = pick_op(cal_curve)
    assert op is not None, "no v2 threshold meets the FA budget on validation"
    return thr_rate, op["thr"], op, cal_curve


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def make_figure(test_curves, ops, fault_example, path):
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    colors = {"v1 @0.55": "#7f8c8d", "v1 calibrated": "#c0392b",
              "rate threshold": "#888888", "v2 (6f + guard)": "#1a7a4a"}
    curve_colors = {"v1 (linear 2f)": "#c0392b", "rate threshold": "#888888",
                    "v2 (6f + rate guard)": "#1a7a4a"}

    for name, cv in test_curves.items():
        pts = [(c["fa_per_hr"], c["sens"], c["lat_med"]) for c in cv
               if c["lat_med"] is not None]
        fa = [p[0] for p in pts]; se = [p[1] for p in pts]
        lm = [1000 * p[2] for p in pts]
        ax[0, 0].plot(fa, se, "o-", ms=3, lw=1.2,
                      color=curve_colors[name], label=name)
        ax[0, 1].plot(fa, lm, "o-", ms=3, lw=1.2,
                      color=curve_colors[name], label=name)
    for a, yl, ttl in [(ax[0, 0], "event sensitivity",
                        "Sensitivity vs false alarms (held-out test)"),
                       (ax[0, 1], "median detection latency [ms]",
                        "Latency vs false alarms (held-out test)")]:
        a.set_xscale("symlog", linthresh=1)
        a.set_xlabel("false alarms per hour"); a.set_ylabel(yl)
        a.set_title(ttl, fontsize=11); a.grid(alpha=0.3)
        a.axvline(FA_TARGET, color="k", ls=":", lw=1)
    ax[0, 0].legend(fontsize=8)

    # ---- panel c: frozen-threshold operating points ----------------------
    names = list(ops.keys())
    sens = [ops[n]["sens"] for n in names]
    lats = [1000 * ops[n]["lat_med"] if ops[n]["lat_med"] else 0.0
            for n in names]
    xpos = np.arange(len(names))
    a = ax[1, 0]; a2 = a.twinx()
    a.bar(xpos - 0.18, sens, 0.36, color=[colors[n] for n in names],
          label="sensitivity")
    a2.bar(xpos + 0.18, lats, 0.36, color=[colors[n] for n in names],
           alpha=0.45, label="median latency")
    for x, s_, l_, n in zip(xpos, sens, lats, names):
        a.text(x - 0.18, s_ + 0.01, f"{s_:.2f}", ha="center", fontsize=8)
        a2.text(x + 0.18, l_ + 2, f"{l_:.0f}", ha="center", fontsize=8)
        a.text(x, -0.14, f"FA/h {ops[n]['fa_per_hr']:.1f}", ha="center",
               fontsize=7, transform=a.get_xaxis_transform())
    a.set_xticks(xpos); a.set_xticklabels(names, fontsize=8)
    a.set_ylabel("event sensitivity (solid)")
    a2.set_ylabel("median latency [ms] (faded)")
    a.set_ylim(0, 1.0)
    a.set_title("Frozen-threshold operating points on test", fontsize=11)
    a.grid(alpha=0.3, axis="y")

    # ---- panel d: fault-injection timeline --------------------------------
    a = ax[1, 1]
    tgrid = (np.arange(len(fault_example["measured"])) + 1) * DT
    meas = np.array(fault_example["measured"])
    a.plot(tgrid, meas, lw=0.5, color="#2471a3", alpha=0.6,
           label="measured angle (zero dropout 2-3 s)")
    a.plot(fault_example["v1_score_times"],
           fault_example["v1_score"], lw=1.2, color="#c0392b",
           label="v1 score (blind to fault)")
    a.plot(tgrid, np.array(fault_example["v2_fault"]) * 1.2 - 1.4, lw=1.5,
           color="#1a7a4a", label="v2 fault flag (fail-safe release)")
    a.axvspan(FAULT_T0, FAULT_T1, color="k", alpha=0.08)
    a.set_xlabel("time [s]"); a.set_ylabel("signal / score")
    a.set_title("Sensor dropout: v1 scores through it, v2 flags it",
                fontsize=11)
    a.legend(fontsize=8); a.grid(alpha=0.3)

    fig.suptitle("Posture Perfector v2 safety layer vs v1 "
                 "(held-out test, frozen thresholds)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    t_start = time.time()
    rng_info = {"train_seeds": TRAIN_SEEDS,
                "val_seeds": [s + VAL_OFFSET for s in TRAIN_SEEDS],
                "test_seeds": [s + TEST_OFFSET for s in TRAIN_SEEDS]}
    print("tiers:", rng_info)

    # ---------------- gates 1-3: feature parity ---------------------------
    d_f2 = gate_f2_parity()
    print(f"[gate] offline F2 vs original feature stream: max|diff| = {d_f2:.3g}")
    assert d_f2 <= 1e-9, d_f2
    d_feat, d_score = gate_streaming_parity()
    print(f"[gate] streaming vs vectorized: feat {d_feat:.3g}, "
          f"score {d_score:.3g}")
    assert d_feat <= 1e-9 and d_score <= 1e-9

    # ---------------- training --------------------------------------------
    X6_all, y_all = [], []
    for s in TRAIN_SEEDS:
        for stream in gen_training_streams(s):
            X6, y = rows_from_stream(stream)
            X6_all.append(X6); y_all.append(y)
    X6 = np.vstack(X6_all); y = np.concatenate(y_all)
    X2 = X6[:, V1_COLS]
    print(f"training windows: {len(y)} "
          f"(normal {int((y == 0).sum())}, flail {int((y == 1).sum())})")

    v1 = LinearRegression().fit(X2, y)
    det = SafetyDetectorV2().fit(X6, y)
    print("v1 coef:", v1.coef_, v1.intercept_)
    print("v2 coef:", det.coef, det.intercept)

    # ---------------- validation (calibration only) -----------------------
    val_runs = []
    for s in TRAIN_SEEDS:
        val_runs += gen_eval_streams(s + VAL_OFFSET, n_normal=300, n_flail=30)
    sv1_val = [lin_score(r["F6"][:, V1_COLS], v1.coef_, v1.intercept_)
               for r in val_runs]
    sv2_val = [det.score_offline(r["F6"]) for r in val_runs]
    rate_val = [r["F6"][:, 0] for r in val_runs]
    for r in val_runs:
        del r["F6"]
    val_normal_h = sum(r["duration"] for r in val_runs
                       if r["label"] == 0) / 3600.0
    print(f"validation: {len(val_runs)} runs, {val_normal_h:.2f} h normal")

    thr_rate, thr_model, val_op_v2, _ = calibrate_v2(val_runs, sv2_val,
                                                     rate_val)
    det.calibrate(thr_model, thr_rate)
    v1_grid = np.linspace(0.05, 1.3, 70)        # same grid as sim_study
    rate_grid = np.linspace(0.4, 10.0, 70)
    val_op_v1 = pick_op(curve(val_runs, sv1_val, v1_grid))
    val_op_rate = pick_op(curve(val_runs, rate_val, rate_grid))
    thr_v1 = val_op_v1["thr"]
    thr_rate_only = val_op_rate["thr"]
    print(f"calibrated: thr_model={thr_model:.4f} thr_rate={thr_rate:.3f} "
          f"thr_v1={thr_v1:.4f} thr_rate_only={thr_rate_only:.3f}")
    print(f"validation ops: v2 {val_op_v2}")

    # ---------------- held-out test (frozen thresholds, touched once) -----
    test_runs = []
    for s in TRAIN_SEEDS:
        test_runs += gen_eval_streams(s + TEST_OFFSET, n_normal=120,
                                      n_flail=20, keep_measured=True)
    sv1 = [lin_score(r["F6"][:, V1_COLS], v1.coef_, v1.intercept_)
           for r in test_runs]
    sv2 = [det.score_offline(r["F6"]) for r in test_runs]
    rate = [r["F6"][:, 0] for r in test_runs]
    v2_alarm = [det.alarm_offline(r["F6"]).astype(np.float64)
                for r in test_runs]
    for r in test_runs:
        del r["F6"]
    print(f"test: {len(test_runs)} runs")

    ops = {
        "v1 @0.55": op_at(test_runs, sv1, V1_THRESH),
        "v1 calibrated": op_at(test_runs, sv1, thr_v1),
        "rate threshold": op_at(test_runs, rate, thr_rate_only),
        "v2 (6f + guard)": op_at(test_runs, v2_alarm, 0.5),
    }
    ops["v2 (6f + guard)"]["thr"] = thr_model       # report the real threshold

    # full test curves (figure + context; op thresholds stay frozen)
    v2_grid = threshold_grid(np.concatenate(sv2))
    v2_curve = []
    for thr in v2_grid:
        comb = [((s > thr) | (ra > thr_rate)).astype(np.float64)
                for s, ra in zip(sv2, rate)]
        fa, sens, lat = evaluate(test_runs, comb, 0.5)
        v2_curve.append({"thr": float(thr), "fa_per_hr": float(fa),
                         "sens": float(sens),
                         "lat_med": float(np.median(lat)) if lat else None,
                         "lat_p90": float(np.percentile(lat, 90)) if lat else None})
    test_curves = {"v1 (linear 2f)": curve(test_runs, sv1, v1_grid),
                   "rate threshold": curve(test_runs, rate, rate_grid),
                   "v2 (6f + rate guard)": v2_curve}

    # Test-picked ops (threshold chosen ON test; context only, quantifies
    # the validation->test calibration drift. Not the headline numbers.)
    test_picked = {name: pick_op(cv) for name, cv in test_curves.items()}

    # ---------------- gate 5: v1 parity with the paper's numbers ----------
    v1_test_pick = test_picked["v1 (linear 2f)"]
    ref = json.loads((STUDY / "results" / "sim_results.json").read_text())
    ref_op = ref["windows"]["150"]["ops"]["linear reg (orig.)"]
    print(f"[gate] v1 test-picked op: {v1_test_pick}")
    print(f"[gate] paper RAW_WIN=150 : {ref_op}")
    assert abs(v1_test_pick["sens"] - ref_op["sens"]) < 1e-9
    assert abs(v1_test_pick["lat_med"] - ref_op["lat_med"]) < 1e-6
    assert abs(v1_test_pick["thr"] - ref_op["thr"]) < 1e-9

    # ---------------- fault injection -------------------------------------
    fault_streams = [r["measured"] for r in test_runs if r["label"] == 0][:30]
    fault_results, fault_example = fault_injection_test(
        fault_streams, det, v1.coef_, float(v1.intercept_), thr_v1)
    for ft, fr in fault_results.items():
        print(f"fault[{ft}]: flag_rate={fr['flag_rate']:.2f} "
              f"lat_med={fr['detect_latency_ms_med']} ms "
              f"lat_max={fr['detect_latency_ms_max']} ms "
              f"v2_alarms={fr['v2_runs_with_alarm_during_fault']} "
              f"v1_spurious={fr['v1_spurious_alarm_events']}")

    # ---------------- closed-loop demo: frantic flail ----------------------
    np.random.seed(7)
    H = run_system_v2(-2.2, 0.25, kp=120.0, kd=8.0, tau_max=40.0,
                      tremor_amp=6.0, tremor_freq=14.0,
                      device_on=True, stretcher_on=True, detector=det)
    tarr = np.array(H["t"]); Farr = np.array(H["F"])
    onset = 0.5
    after = (tarr >= onset) & (Farr == 0.0)
    first_release = float(tarr[after][0]) if after.any() else None
    demo = {"onset_s": onset, "first_F_zero_s": first_release,
            "release_latency_ms": (1000.0 * (first_release - onset)
                                   if first_release else None),
            "within_one_latch": (first_release is not None
                                 and first_release - onset <= LATCH)}
    print("closed-loop demo:", demo)
    assert demo["within_one_latch"]

    # ---------------- outputs ----------------------------------------------
    results = {
        "meta": {"seeds": rng_info, "fa_target": FA_TARGET,
                 "event_window_s": EVENT_WINDOW, "latch_s": LATCH,
                 "feature_names": FEATURE_NAMES,
                 "rate_floor": RATE_FLOOR,
                 "val_normal_hours": val_normal_h,
                 "n_val_runs": len(val_runs), "n_test_runs": len(test_runs),
                 "train_windows": {"normal": int((y == 0).sum()),
                                   "flail": int((y == 1).sum())},
                 "runtime_s": None},
        "gates": {"f2_parity_maxdiff": d_f2,
                  "streaming_feat_maxdiff": d_feat,
                  "streaming_score_maxdiff": d_score,
                  "v1_test_pick": v1_test_pick,
                  "paper_raw150_ref": ref_op},
        "models": {"v1_coef": v1.coef_.tolist(),
                   "v1_intercept": float(v1.intercept_),
                   "v2_coef": det.coef.tolist(),
                   "v2_intercept": det.intercept},
        "calibration": {"thr_model": thr_model, "thr_rate": thr_rate,
                        "thr_v1_calibrated": thr_v1,
                        "thr_rate_only": thr_rate_only,
                        "val_op_v2": val_op_v2, "val_op_v1": val_op_v1,
                        "val_op_rate": val_op_rate},
        "test_ops": ops,
        "test_picked_ops": test_picked,
        "test_curves": test_curves,
        "fault_injection": fault_results,
        "closed_loop_demo": demo,
    }
    results["meta"]["runtime_s"] = time.time() - t_start

    out_json = STUDY / "results" / "sim_v2_results.json"
    out_json.write_text(json.dumps(results, indent=1))
    det.save(STUDY / "models" / "sim_v2_detector.pkl")
    make_figure(test_curves, ops, fault_example,
                STUDY / "figures" / "sim_v2_comparison.png")

    # ---------------- printed summary --------------------------------------
    print("\n===== HELD-OUT TEST (frozen thresholds) =====")
    print(f"{'detector':18s} {'thr':>8s} {'FA/h':>6s} {'sens':>6s} "
          f"{'lat_med':>8s} {'lat_p90':>8s}")
    for nm, op in ops.items():
        lm = f"{1000 * op['lat_med']:.0f} ms" if op["lat_med"] else "--"
        lp = f"{1000 * op['lat_p90']:.0f} ms" if op["lat_p90"] else "--"
        print(f"{nm:18s} {op['thr']:8.3f} {op['fa_per_hr']:6.1f} "
              f"{op['sens']:6.2f} {lm:>8s} {lp:>8s}")
    print(f"\nwrote {out_json}")
    print(f"total runtime: {results['meta']['runtime_s']:.0f} s")
    return results


if __name__ == "__main__":
    main()
