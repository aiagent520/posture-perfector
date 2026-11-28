#!/usr/bin/env python3
"""
Rebuilt evaluation of the Posture Perfector flail detector.

Imports the original simulation module UNCHANGED and re-evaluates it the way a
safety detector must be evaluated:

  * held-out test runs (fresh scenario draws, unseen parameter ranges, seeds
    disjoint from training),
  * event-based metrics: per-event sensitivity, detection latency from motion
    onset, and false alarms per hour of normal activity,
  * baselines: plain rate threshold and logistic regression vs. the original
    LinearRegression detector,
  * sweep of the raw feature window (RAW_WIN) to expose the latency/reliability
    tradeoff,
  * plus the held-out window-level confusion at the original 0.55 threshold,
    for direct comparison with the training-set accuracy reported in the slides.

Outputs: results/sim_results.json, figures/sim_latency_vs_fa.png,
         figures/sim_window_tradeoff.png
"""
import json
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIM_PATH = ROOT.parent / "posture_perfector_simulation.py"

spec = importlib.util.spec_from_file_location("pp_sim", SIM_PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)          # defines constants + run_system etc.

DT = mod.dt
LATCH = mod.FLAIL_LATCH               # 0.5 s, used to group alarm events
EVENT_WINDOW = 1.0                    # alarm within [onset, onset+1.0 s] counts
FA_TARGET = 5.0                       # ops point: false alarms per hour


# --------------------------------------------------------------------------
# Passive feature recorder: lets run_system hand us the per-step features
# without affecting the dynamics (score stays 0, devices stay off anyway).
# --------------------------------------------------------------------------
class FeatureRecorder:
    def __init__(self):
        self.rows = []

    def predict(self, X):
        self.rows.append((float(X[0][0]), float(X[0][1])))
        return np.array([0.0])


# --------------------------------------------------------------------------
# Training rows: the same scenario mix as the original train_flail_model(),
# regenerated under a controlled seed (no plotting, no training-set eval).
# --------------------------------------------------------------------------
def gen_training_rows(seed, loops=2, n_back_flail=8, n_fwd_flail=4):
    np.random.seed(seed)
    rows = []
    for _ in range(loops):
        rows += mod.idle(run_label=0)["features"]
        rows += mod.run_system(-np.random.uniform(0.8, 1.5), np.random.uniform(1.5, 3.0),
                               run_label=0)["features"]
        rows += mod.run_system(+np.random.uniform(0.8, 1.5), np.random.uniform(1.5, 3.0),
                               run_label=0)["features"]
        rows += mod.fast_forward_reach(run_label=0)["features"]
        rows += mod.run_system(-np.random.uniform(1.4, 2.0), np.random.uniform(0.3, 0.5),
                               kp=80.0, kd=8.0, tau_max=25.0, run_label=0)["features"]
        rows += mod.run_system(np.random.choice([-1, 1]) * np.random.uniform(1.0, 1.6),
                               np.random.uniform(0.7, 1.2), kp=40.0, kd=7.0,
                               tau_max=12.0, run_label=0)["features"]
        rows += mod.run_system(np.random.choice([-1, 1]) * np.random.uniform(0.6, 1.0),
                               np.random.uniform(1.5, 2.5), kp=15.0, kd=4.0, tau_max=5.0,
                               tremor_amp=1.0, tremor_freq=10.0, run_label=0)["features"]
        rows += mod.run_system(+np.random.uniform(0.8, 1.2), np.random.uniform(0.8, 1.4),
                               start_time=np.random.uniform(0.3, 1.0),
                               run_label=0)["features"]
    for _ in range(n_back_flail):
        rows += mod.run_system(-np.random.uniform(1.8, 2.6), np.random.uniform(0.2, 0.35),
                               kp=np.random.uniform(100, 140), kd=8.0, tau_max=40.0,
                               tremor_amp=np.random.uniform(4, 8), tremor_freq=14.0,
                               run_label=1)["features"]
    for _ in range(n_fwd_flail):
        rows += mod.run_system(+np.random.uniform(1.8, 2.4), np.random.uniform(0.2, 0.35),
                               kp=np.random.uniform(100, 140), kd=8.0, tau_max=40.0,
                               tremor_amp=np.random.uniform(4, 8),
                               tremor_freq=np.random.uniform(11, 16),
                               run_label=1)["features"]
    data = np.array(rows)
    return data[:, 0:2], data[:, 2]


# --------------------------------------------------------------------------
# Held-out test runs. Each run is simulated once with a passive recorder;
# every detector is then scored offline on the identical feature stream.
# Parameter ranges deliberately extend beyond the training ranges (OOD).
# --------------------------------------------------------------------------
def _capture(run_fn, label, onset, **kw):
    rec = FeatureRecorder()
    H = run_fn(model=rec, device_on=False, stretcher_on=False, **kw)
    n = len(H["t"])
    feats = np.array(rec.rows)                       # one row per step >= RAW_WIN
    t0 = n - len(feats)                              # first step with features
    times = (np.arange(t0, n) + 1) * DT
    omega = np.array(H["omega"])
    return {"times": times, "feats": feats, "label": label, "onset": onset,
            "omega": omega, "duration": n * DT}


def gen_test_runs(seed, n_normal=120, n_flail=20):
    np.random.seed(seed)
    runs = []
    for k in range(n_normal):
        kind = k % 5
        start = float(np.random.uniform(0.3, 1.0))
        if kind == 0:      # idle
            runs.append(_capture(
                lambda **kw: mod.run_system(0.0, 1.0, start_time=0.0, kp=4.0,
                                            kd=1.5, tau_max=3.0, **kw), 0, None))
        elif kind == 1:    # slow everyday rotation (slightly wider than train)
            runs.append(_capture(
                lambda **kw: mod.run_system(np.random.choice([-1, 1]) *
                                            np.random.uniform(0.7, 1.7),
                                            np.random.uniform(1.3, 3.2),
                                            start_time=start, **kw), 0, None))
        elif kind == 2:    # fast deliberate reach — hard negative, OOD-fast
            runs.append(_capture(
                lambda **kw: mod.run_system(np.random.choice([-1, 1]) *
                                            np.random.uniform(1.5, 2.1),
                                            np.random.uniform(0.25, 0.45),
                                            start_time=start, kp=np.random.uniform(60, 100),
                                            kd=8.0, tau_max=28.0, **kw), 0, None))
        elif kind == 3:    # medium motion
            runs.append(_capture(
                lambda **kw: mod.run_system(np.random.choice([-1, 1]) *
                                            np.random.uniform(0.9, 1.7),
                                            np.random.uniform(0.6, 1.3),
                                            start_time=start, kp=40.0, kd=7.0,
                                            tau_max=14.0, **kw), 0, None))
        else:              # shaky-but-slow user, tremor slightly stronger than train
            runs.append(_capture(
                lambda **kw: mod.run_system(np.random.choice([-1, 1]) *
                                            np.random.uniform(0.5, 1.1),
                                            np.random.uniform(1.4, 2.6),
                                            start_time=start, kp=15.0, kd=4.0,
                                            tau_max=5.0,
                                            tremor_amp=np.random.uniform(0.8, 1.6),
                                            tremor_freq=np.random.uniform(8, 12),
                                            **kw), 0, None))
    for k in range(n_flail):
        start = float(np.random.uniform(0.3, 1.2))
        sign = -1 if k % 3 else +1                   # both directions
        runs.append(_capture(
            lambda **kw: mod.run_system(sign * np.random.uniform(1.7, 2.7),
                                        np.random.uniform(0.15, 0.4),
                                        start_time=start,
                                        kp=np.random.uniform(85, 160),   # OOD range
                                        kd=8.0, tau_max=42.0,
                                        tremor_amp=np.random.uniform(3, 9),
                                        tremor_freq=np.random.uniform(10, 17),
                                        **kw), 1, start))
    return runs


# --------------------------------------------------------------------------
# Detectors (scored offline on recorded feature streams)
# --------------------------------------------------------------------------
def fit_detectors(Xtr, ytr):
    lin = LinearRegression().fit(Xtr, ytr)
    logit = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
    return {
        "rate threshold":     lambda F: F[:, 1],
        "linear reg (orig.)": lambda F: F @ lin.coef_ + lin.intercept_,
        "logistic reg":       lambda F: logit.predict_proba(F)[:, 1],
    }, lin


def alarm_events(times, scores, thr):
    """Group threshold crossings into events using the device's 0.5 s latch."""
    events, t_latch = [], -np.inf
    for t, s in zip(times, scores):
        if s > thr:
            if t > t_latch:
                events.append(t)
            t_latch = t + LATCH
    return events


def evaluate(runs, score_fn, thr):
    fa, normal_time = 0, 0.0
    hits, latencies = 0, []
    n_flail = 0
    for r in runs:
        ev = alarm_events(r["times"], score_fn(r["feats"]), thr)
        if r["label"] == 0:
            fa += len(ev)
            normal_time += r["duration"]
        else:
            n_flail += 1
            good = [t for t in ev if r["onset"] <= t <= r["onset"] + EVENT_WINDOW]
            if good:
                hits += 1
                latencies.append(good[0] - r["onset"])
    fa_per_hr = fa / (normal_time / 3600.0)
    sens = hits / n_flail if n_flail else float("nan")
    return fa_per_hr, sens, latencies


def curve(runs, score_fn, thresholds):
    out = []
    for thr in thresholds:
        fa, sens, lat = evaluate(runs, score_fn, thr)
        out.append({"thr": float(thr), "fa_per_hr": float(fa), "sens": float(sens),
                    "lat_med": float(np.median(lat)) if lat else None,
                    "lat_p90": float(np.percentile(lat, 90)) if lat else None})
    return out


def pick_operating_point(cv, fa_target=FA_TARGET):
    ok = [c for c in cv if c["fa_per_hr"] <= fa_target and c["lat_med"] is not None]
    if not ok:
        return None
    return max(ok, key=lambda c: (c["sens"], -(c["lat_med"] or 9)))


# --------------------------------------------------------------------------
# Held-out window-level confusion for the ORIGINAL detector at 0.55
# (the honest counterpart of the training-set 99.8% number).
# --------------------------------------------------------------------------
def window_confusion(runs, lin, raw_win):
    tp = fp = tn = fn = 0
    for r in runs:
        inst = (np.abs(r["omega"]) > 2.0).astype(int) * r["label"]
        n = len(inst)
        scores = r["feats"] @ lin.coef_ + lin.intercept_
        t0 = n - len(scores)
        for j in range(0, len(scores), 20):                  # same stride as original
            i = t0 + j
            win = inst[i - raw_win + 1:i + 1]
            if len(set(win.tolist())) != 1:
                continue                                     # original ambiguity rule
            y, p = win[0], int(scores[j] > mod.FLAIL_THRESH)
            tp += (y == 1 and p == 1); fp += (y == 0 and p == 1)
            tn += (y == 0 and p == 0); fn += (y == 1 and p == 0)
    return {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    seeds = [11, 42, 77]
    windows = [50, 100, 150, 250]                    # samples @1 kHz = 0.05-0.25 s
    thresholds = {
        "rate threshold":     np.linspace(0.4, 10.0, 70),
        "linear reg (orig.)": np.linspace(0.05, 1.3, 70),
        "logistic reg":       np.linspace(0.02, 0.995, 70),
    }
    results = {"windows": {}, "confusion_heldout": None, "noise_floor": None,
               "meta": {"seeds": seeds, "fa_target": FA_TARGET,
                        "event_window_s": EVENT_WINDOW, "latch_s": LATCH}}

    for rw in windows:
        mod.RAW_WIN = rw
        pooled_runs, Xtr_all, ytr_all = [], [], []
        for s in seeds:
            Xtr, ytr = gen_training_rows(s)
            Xtr_all.append(Xtr); ytr_all.append(ytr)
            pooled_runs += gen_test_runs(s + 1000)
        Xtr = np.vstack(Xtr_all); ytr = np.concatenate(ytr_all)
        dets, lin = fit_detectors(Xtr, ytr)

        wres = {"train_windows": {"normal": int((ytr == 0).sum()),
                                  "flail": int((ytr == 1).sum())},
                "curves": {}, "ops": {}}
        for name, fn in dets.items():
            cv = curve(pooled_runs, fn, thresholds[name])
            wres["curves"][name] = cv
            wres["ops"][name] = pick_operating_point(cv)
        results["windows"][str(rw)] = wres

        if rw == 150:    # original configuration: extra diagnostics
            results["confusion_heldout"] = window_confusion(pooled_runs, lin, rw)
            idle_runs = [r for r in pooled_runs
                         if r["label"] == 0 and np.abs(r["omega"]).max() < 0.2]
            if idle_runs:
                speeds = np.concatenate([r["feats"][:, 1] for r in idle_runs])
                results["noise_floor"] = {
                    "p99_abs_fomega_idle": float(np.percentile(speeds, 99)),
                    "max_abs_fomega_idle": float(speeds.max())}
        print(f"RAW_WIN={rw}: done "
              f"({len(pooled_runs)} test runs, {len(ytr)} training windows)")

    (ROOT / "results" / "sim_results.json").write_text(json.dumps(results, indent=1))

    # ---------------- figure 1: latency vs FA/hour at the original window ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    colors = {"rate threshold": "#888888", "linear reg (orig.)": "#c0392b",
              "logistic reg": "#2471a3"}
    for name, cv in results["windows"]["150"]["curves"].items():
        pts = [(c["fa_per_hr"], c["sens"], c["lat_med"]) for c in cv
               if c["lat_med"] is not None]
        fa = [p[0] for p in pts]; se = [p[1] for p in pts]; lm = [p[2] for p in pts]
        ax[0].plot(fa, se, "o-", ms=3, lw=1.2, color=colors[name], label=name)
        ax[1].plot(fa, [1000 * v for v in lm], "o-", ms=3, lw=1.2,
                   color=colors[name], label=name)
    for a, yl, ttl in [(ax[0], "event sensitivity",
                        "Sensitivity vs false alarms (held-out)"),
                       (ax[1], "median detection latency [ms]",
                        "Latency vs false alarms (held-out)")]:
        a.set_xscale("symlog", linthresh=1); a.set_xlabel("false alarms per hour")
        a.set_ylabel(yl); a.set_title(ttl, fontsize=11); a.grid(alpha=0.3)
        a.axvline(FA_TARGET, color="k", ls=":", lw=1)
    ax[0].legend(fontsize=9)
    fig.suptitle("Flail detector, RAW_WIN = 150 (0.15 s) — held-out evaluation",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "sim_latency_vs_fa.png", dpi=160)

    # ---------------- figure 2: window-length tradeoff ------------------------
    fig2, ax2 = plt.subplots(figsize=(7.2, 4.6))
    for name in colors:
        xs, lat, sens = [], [], []
        for rw in windows:
            op = results["windows"][str(rw)]["ops"][name]
            if op:
                xs.append(rw); lat.append(1000 * op["lat_med"]); sens.append(op["sens"])
        ax2.plot(xs, lat, "o-", color=colors[name], label=f"{name} (latency)")
        for x, l, s_ in zip(xs, lat, sens):
            ax2.annotate(f"{s_:.2f}", (x, l), textcoords="offset points",
                         xytext=(4, 6), fontsize=8, color=colors[name])
    ax2.set_xlabel("raw feature window RAW_WIN [samples @ 1 kHz]")
    ax2.set_ylabel(f"median detection latency [ms] at ≤{FA_TARGET:.0f} FA/h")
    ax2.set_title("Window length vs latency (labels = sensitivity at that point)",
                  fontsize=11)
    ax2.grid(alpha=0.3); ax2.legend(fontsize=9)
    fig2.tight_layout()
    fig2.savefig(ROOT / "figures" / "sim_window_tradeoff.png", dpi=160)

    # ---------------- console summary ----------------------------------------
    print("\n===== HELD-OUT SUMMARY (RAW_WIN=150) =====")
    cm = results["confusion_heldout"]
    prec = cm["tp"] / max(cm["tp"] + cm["fp"], 1)
    rec = cm["tp"] / max(cm["tp"] + cm["fn"], 1)
    print(f"original detector @0.55, held-out windows: "
          f"TP={cm['tp']} FP={cm['fp']} TN={cm['tn']} FN={cm['fn']} "
          f"-> flail precision {prec:.3f}, flail recall {rec:.3f}")
    if results["noise_floor"]:
        print("idle |fomega| p99 =",
              f"{results['noise_floor']['p99_abs_fomega_idle']:.3f} rad/s "
              f"(claimed noise floor ~0.3)")
    for name in colors:
        op = results["windows"]["150"]["ops"][name]
        if op:
            print(f"{name:22s} @ ≤{FA_TARGET:.0f} FA/h: sens={op['sens']:.2f} "
                  f"lat_med={1000*op['lat_med']:.0f} ms  "
                  f"lat_p90={1000*op['lat_p90']:.0f} ms  (thr={op['thr']:.3f})")
        else:
            print(f"{name:22s} @ ≤{FA_TARGET:.0f} FA/h: no threshold reaches target")


if __name__ == "__main__":
    main()
