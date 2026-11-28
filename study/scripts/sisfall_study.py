#!/usr/bin/env python3
"""
SisFall study v2: the Posture Perfector detector family on real waist IMU data.

SisFall (Sucerquia et al., Sensors 2017, CC-BY): 38 subjects, 200 Hz,
ADXL345 accelerometer + ITG3200 gyroscope, 19 ADL types + 15 fall types.

Changes vs v1:
  * shared feature code (fd_common) with an 8-feature superset; the original
    two Posture Perfector features are columns 0-1, so "2f" detectors are the
    faithful transplant and "8f" detectors answer whether the failure is
    feature poverty or model class,
  * threshold grid densified near the false-alarm knee,
  * per-fall-type / young-vs-elderly breakdowns, fraction of falls detectable
    with >= 150 ms lead (the device's claimed release time),
  * subject-level bootstrap CIs at the operating point,
  * trained models pickled for the UniVrFall transfer experiment.

Protocol (unchanged): train SA01-SA15; test SA16-SA23 + SE01-SE15.
Fall trials: impact = peak |acc|; detection = first alarm in
[impact-2 s, impact]; lead = impact - alarm. ADL trials: FA events/hour.

Outputs: results/sisfall_results.json, models/sisfall_models_win30.pkl,
         figures/sisfall_leadtime_vs_fa.png, figures/sisfall_falltype.png
"""
import io
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fd_common import (features8, fit_detectors, alarm_events,
                       threshold_grid, ops_point, DETECTOR_NAMES)

ROOT = HERE.parent
DATA = ROOT / "data" / "SisFall_dataset"

FS = 200.0
STRIDE = 10                      # 50 ms
MA_N = 25                        # 125 ms gyro moving average
LATCH = 0.5
PRE_IMPACT = 2.0
FA_TARGET = 5.0
LEAD_REQ = 0.15                  # device's claimed release time [s]
WINDOWS = [20, 30, 60, 100]      # 0.10 / 0.15 / 0.30 / 0.50 s
FULL_WIN = 30

TRAIN_SUBJ = {f"SA{i:02d}" for i in range(1, 16)}

ACC_SCALE = 32.0 / 8192.0        # ADXL345 -> g
GYR_SCALE = 4000.0 / 65536.0 * np.pi / 180.0   # ITG3200 -> rad/s


def load_trial(path):
    txt = path.read_text().replace(";", "")
    df = pd.read_csv(io.StringIO(txt), header=None, usecols=range(6),
                     skip_blank_lines=True)
    arr = df.to_numpy(dtype=np.float32)
    return arr[:, 0:3] * ACC_SCALE, arr[:, 3:6] * GYR_SCALE


def collect(win):
    train = {"X": [], "y": []}
    test = {"falls": [], "adls": []}
    for p in sorted(DATA.glob("S*/[DF]*.txt")):
        m = re.match(r"([DF])(\d+)_(S[AE]\d+)_R(\d+)", p.stem)
        if not m:
            continue
        kind, num, subj, _ = m.groups()
        code = f"{kind}{int(num):02d}"
        try:
            acc, gyr = load_trial(p)
        except Exception as e:
            print("skip", p.name, e)
            continue
        f = features8(acc, gyr, FS, win, STRIDE, MA_N)
        if f is None:
            continue
        if subj in TRAIN_SUBJ:
            if kind == "D":
                train["X"].append(f["F"])
                train["y"].append(np.zeros(len(f["F"]), dtype=np.int8))
            else:
                t_imp = (int(np.argmax(f["amag"])) + 1) / FS
                sel = (f["t"] >= t_imp - 1.0) & (f["t"] <= t_imp)
                train["X"].append(f["F"][sel])
                train["y"].append(np.ones(int(sel.sum()), dtype=np.int8))
        else:
            rec = {"t": f["t"], "F": f["F"], "dur": f["dur"],
                   "subj": subj, "code": code,
                   "age": "elderly" if subj.startswith("SE") else "young"}
            if kind == "D":
                test["adls"].append(rec)
            else:
                rec["t_imp"] = (int(np.argmax(f["amag"])) + 1) / FS
                test["falls"].append(rec)
    X = np.vstack(train["X"])
    y = np.concatenate(train["y"])
    return X, y, test


def eval_at(test, scores_adl, scores_fall, thr):
    """scores_* are precomputed per-trial score arrays (same order as test)."""
    fa, hours = 0, 0.0
    fa_by_subj, hrs_by_subj = {}, {}
    for tr, s in zip(test["adls"], scores_adl):
        n_ev = len(alarm_events(tr["t"], s, thr, LATCH))
        fa += n_ev
        hours += tr["dur"] / 3600.0
        fa_by_subj[tr["subj"]] = fa_by_subj.get(tr["subj"], 0) + n_ev
        hrs_by_subj[tr["subj"]] = (hrs_by_subj.get(tr["subj"], 0.0)
                                   + tr["dur"] / 3600.0)
    hits, leads, per_fall = 0, [], []
    for tr, s in zip(test["falls"], scores_fall):
        ev = alarm_events(tr["t"], s, thr, LATCH)
        good = ev[(ev >= tr["t_imp"] - PRE_IMPACT) & (ev <= tr["t_imp"])]
        lead = float(tr["t_imp"] - good[0]) if good.size else None
        per_fall.append({"subj": tr["subj"], "code": tr["code"],
                         "age": tr["age"], "lead": lead})
        if lead is not None:
            hits += 1
            leads.append(lead)
    out = {
        "fa_per_hr": fa / hours,
        "sens": hits / len(test["falls"]),
        "sens_lead150": (sum(1 for q in per_fall
                             if q["lead"] is not None and q["lead"] >= LEAD_REQ)
                         / len(test["falls"])),
        "lead_med": float(np.median(leads)) if leads else None,
        "lead_p10": float(np.percentile(leads, 10)) if leads else None,
    }
    return out, per_fall, fa_by_subj, hrs_by_subj


def bootstrap_ci(test, per_fall, fa_by_subj, hrs_by_subj, n_boot=2000, seed=7):
    """Resample test subjects with replacement; CI for sens and FA/h."""
    rng = np.random.default_rng(seed)
    subjects = sorted({tr["subj"] for tr in test["adls"] + test["falls"]})
    falls_by = {}
    for q in per_fall:
        falls_by.setdefault(q["subj"], []).append(q["lead"] is not None)
    sens_bs, fa_bs = [], []
    for _ in range(n_boot):
        pick = rng.choice(subjects, size=len(subjects), replace=True)
        f_tot = f_hit = fa = hrs = 0
        for s in pick:
            fl = falls_by.get(s, [])
            f_tot += len(fl)
            f_hit += sum(fl)
            fa += fa_by_subj.get(s, 0)
            hrs += hrs_by_subj.get(s, 0.0)
        if f_tot:
            sens_bs.append(f_hit / f_tot)
        if hrs:
            fa_bs.append(fa / hrs)
    return {"sens_ci95": [float(np.percentile(sens_bs, 2.5)),
                          float(np.percentile(sens_bs, 97.5))],
            "fa_ci95": [float(np.percentile(fa_bs, 2.5)),
                        float(np.percentile(fa_bs, 97.5))]}


def main():
    results = {"windows": {}, "meta": {
        "dataset": "SisFall (Sucerquia et al. 2017), CC-BY",
        "train_subjects": sorted(TRAIN_SUBJ), "fa_target": FA_TARGET,
        "stride_s": STRIDE / FS, "gyro_ma_s": MA_N / FS,
        "pre_impact_window_s": PRE_IMPACT, "lead_required_s": LEAD_REQ,
        "latch_s": LATCH}}

    for win in WINDOWS:
        X, y, test = collect(win)
        fns, models = fit_detectors(X, y)
        train_scores = {name: fn(X) for name, fn in fns.items()}
        # precompute test scores once per detector
        sc_adl = {n: [fns[n](tr["F"]) for tr in test["adls"]]
                  for n in DETECTOR_NAMES}
        sc_fall = {n: [fns[n](tr["F"]) for tr in test["falls"]]
                   for n in DETECTOR_NAMES}

        wres = {"train_windows": {"normal": int((y == 0).sum()),
                                  "fall": int((y == 1).sum())},
                "n_test_falls": len(test["falls"]),
                "n_test_adls": len(test["adls"]),
                "adl_hours": float(sum(t["dur"] for t in test["adls"]) / 3600.0),
                "curves": {}, "ops": {}}

        for name in DETECTOR_NAMES:
            grid = threshold_grid(train_scores[name])
            cv = []
            for thr in grid:
                m, _, _, _ = eval_at(test, sc_adl[name], sc_fall[name],
                                     float(thr))
                m["thr"] = float(thr)
                cv.append(m)
            wres["curves"][name] = cv
            wres["ops"][name] = ops_point(cv, FA_TARGET)
        results["windows"][str(win)] = wres

        print(f"win={win} ({win / FS:.2f}s): falls={wres['n_test_falls']} "
              f"adl_hours={wres['adl_hours']:.2f}")
        for name in DETECTOR_NAMES:
            op = wres["ops"][name]
            if op:
                print(f"  {name:16s} @<={FA_TARGET:.0f} FA/h: "
                      f"sens={op['sens']:.2f} "
                      f"sens(lead>=150ms)={op['sens_lead150']:.2f} "
                      f"lead_med={op['lead_med'] * 1000:.0f} ms")
            else:
                print(f"  {name:16s} @<={FA_TARGET:.0f} FA/h: unreachable")

        if win == FULL_WIN:
            # ---- diagnostics at the device-matched window --------------
            diag = {}
            for name in DETECTOR_NAMES:
                op = wres["ops"][name]
                cv = wres["curves"][name]
                fallback = max((c for c in cv if c["fa_per_hr"] <= 20.0),
                               key=lambda c: c["sens"], default=None)
                ref = op or fallback
                if ref is None:
                    continue
                m, per_fall, fa_s, hrs_s = eval_at(
                    test, sc_adl[name], sc_fall[name], ref["thr"])
                by_type = {}
                for q in per_fall:
                    d = by_type.setdefault(q["code"], {"n": 0, "hit": 0,
                                                       "leads": []})
                    d["n"] += 1
                    if q["lead"] is not None:
                        d["hit"] += 1
                        d["leads"].append(q["lead"])
                for d in by_type.values():
                    d["lead_med"] = (float(np.median(d["leads"]))
                                     if d["leads"] else None)
                    del d["leads"]
                fa_age = {}
                for age in ("young", "elderly"):
                    ss = {tr["subj"] for tr in test["adls"]
                          if tr["age"] == age}
                    h = sum(hrs_s.get(s, 0.0) for s in ss)
                    fa_age[age] = (sum(fa_s.get(s, 0) for s in ss) / h
                                   if h else None)
                diag[name] = {
                    "at_op": op is not None, "thr": ref["thr"],
                    "metrics": m, "by_fall_type": by_type,
                    "fa_per_hr_by_age": fa_age,
                    "bootstrap": bootstrap_ci(test, per_fall, fa_s, hrs_s)}
            results["diagnostics_win30"] = diag

            (ROOT / "models").mkdir(exist_ok=True)
            with open(ROOT / "models" / "sisfall_models_win30.pkl", "wb") as fh:
                pickle.dump({"models": models,
                             "ops": {n: wres["ops"][n] for n in DETECTOR_NAMES},
                             "meta": {"win_s": win / FS,
                                      "stride_s": STRIDE / FS,
                                      "ma_s": MA_N / FS}}, fh)

    (ROOT / "results" / "sisfall_results.json").write_text(
        json.dumps(results, indent=1))

    # ---------------- figure: sens & lead vs FA (win = 0.15 s) --------------
    colors = {"rate threshold": "#888888", "linear 2f": "#c0392b",
              "logistic 2f": "#e67e22", "linear 8f": "#1e8449",
              "logistic 8f": "#2471a3"}
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for name in DETECTOR_NAMES:
        cv = results["windows"][str(FULL_WIN)]["curves"][name]
        pts = sorted((c["fa_per_hr"], c["sens"], c["lead_med"]) for c in cv
                     if c["lead_med"] is not None and c["fa_per_hr"] < 400)
        if not pts:
            continue
        fa = [p[0] for p in pts]
        ax[0].plot(fa, [p[1] for p in pts], "-", lw=1.4,
                   color=colors[name], label=name)
        ax[1].plot(fa, [1000 * p[2] for p in pts], "-", lw=1.4,
                   color=colors[name], label=name)
    for a, yl, ttl in [(ax[0], "fall sensitivity (pre-impact)",
                        "Sensitivity vs false alarms"),
                       (ax[1], "median lead time before impact [ms]",
                        "Warning time vs false alarms")]:
        a.set_xscale("symlog", linthresh=1)
        a.set_xlabel("false alarms per hour of scripted ADLs")
        a.set_ylabel(yl)
        a.set_title(ttl, fontsize=11)
        a.grid(alpha=0.3)
        a.axvline(FA_TARGET, color="k", ls=":", lw=1)
    ax[0].legend(fontsize=8)
    fig.suptitle("SisFall, held-out subjects, window = 0.15 s", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "sisfall_leadtime_vs_fa.png", dpi=160)

    # ---------------- figure: per-fall-type sensitivity ---------------------
    diag = results.get("diagnostics_win30", {})
    show = [n for n in ("linear 2f", "logistic 8f") if n in diag]
    if show:
        codes = sorted(diag[show[0]]["by_fall_type"])
        xx = np.arange(len(codes))
        fig2, ax2 = plt.subplots(figsize=(10, 4.2))
        wdt = 0.38
        for i, name in enumerate(show):
            bt = diag[name]["by_fall_type"]
            vals = [bt[c]["hit"] / bt[c]["n"] for c in codes]
            lbl = (f"{name} ({'op <=5 FA/h' if diag[name]['at_op'] else 'best <=20 FA/h'})")
            ax2.bar(xx + (i - 0.5) * wdt, vals, wdt,
                    color=colors[name], label=lbl)
        ax2.set_xticks(xx, codes, rotation=0, fontsize=8)
        ax2.set_ylabel("pre-impact sensitivity")
        ax2.set_title("SisFall per-fall-type sensitivity, held-out subjects "
                      "(window = 0.15 s)", fontsize=11)
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(fontsize=9)
        fig2.tight_layout()
        fig2.savefig(ROOT / "figures" / "sisfall_falltype.png", dpi=160)
    print("done.")


if __name__ == "__main__":
    main()
