#!/usr/bin/env python3
"""
UNIVRFall study: labeled pre-impact lead times, cross-dataset transfer, and
real-world (construction-site) false-alarm rates.

UNIVRFall (Turetta et al., PerCom Workshops 2026, CC-BY 4.0,
Zenodo 10.5281/zenodo.18346755):
  * laboratory: 29 subjects (SA09-SA37), 100 Hz lower-back IMU (acc in mg,
    gyro in mdps), 21 fall types with human-labeled Fall_onset_frame and
    Fall_impact_frame, plus ~23 ADL tasks per subject;
  * OnField: ~42.6 h of continuous construction-site recordings from 10
    workers, no falls -- a pure real-world false-alarm denominator.

Experiments:
  A. Within-dataset: train on lab subjects SA09-SA23, test on SA24-SA37.
     Detection criterion uses the gold labels: first alarm in
     [onset, impact]; lead = impact - alarm.
  B. Transfer: SisFall-trained detectors (models/sisfall_models_win30.pkl)
     scored on the UNIVRFall lab test subjects, including at the exact
     operating threshold chosen on SisFall (deployment realism).
  C. OnField: false alarms per hour on the construction-site streams for
     every detector/threshold, incl. the fixed SisFall / lab operating
     points -- scripted-ADL FA vs free-living FA.

Outputs: results/univrfall_results.json,
         figures/univr_sens_vs_fa.png, figures/fa_scripted_vs_field.png
"""
import json
import pickle
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import openpyxl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fd_common import (features8, fit_detectors, score_fns, alarm_events,
                       threshold_grid, ops_point, DETECTOR_NAMES)

ROOT = HERE.parent
LAB = ROOT / "data" / "UniVrFall_Dataset" / "laboratory"
FIELD = ROOT / "data" / "UniVrFall_Dataset" / "OnField"

FS = 100.0
WIN = 15                     # 0.15 s, matches the device window
STRIDE = 5                   # 50 ms
MA_N = 13                    # 130 ms (closest to SisFall's 125 ms)
LATCH = 0.5
FA_TARGET = 5.0
LEAD_REQ = 0.15

TRAIN_SUBJ = {f"SA{i:02d}" for i in range(9, 24)}    # SA09-SA23
ACC_S = 1.0 / 1000.0                                  # mg -> g
GYR_S = np.pi / 180.0 / 1000.0                        # mdps -> rad/s

LAB_COLS = ["AccX", "AccY", "AccZ", "GyrX", "GyrY", "GyrZ"]
FIELD_COLS = ["accX", "accY", "accZ", "gyrX", "gyrY", "gyrZ"]


def load_labels(subj):
    """{(task_id, trial_id): (onset_frame, impact_frame)} + fall task ids."""
    wb = openpyxl.load_workbook(LAB / "labels_data" / f"{subj}_label.xlsx",
                                read_only=True)
    ws = wb.active
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        code, _desc, trial, onset, impact = row[:5]
        if code is None:
            continue
        m = re.match(r"F\d+\s*\((\d+)\)", str(code))
        if not m or onset is None or impact is None:
            continue
        out[(int(m.group(1)), int(trial))] = (int(onset), int(impact))
    wb.close()
    return out


def load_lab_csv(path):
    df = pd.read_csv(path, usecols=LAB_COLS)
    acc = df[LAB_COLS[:3]].to_numpy(np.float32) * ACC_S
    gyr = df[LAB_COLS[3:]].to_numpy(np.float32) * GYR_S
    return acc, gyr


def collect_lab():
    train = {"X": [], "y": []}
    test = {"falls": [], "adls": []}
    n_train_falls = n_train_adls = 0
    for sd in sorted(LAB.glob("sensors_data/SA*")):
        subj = sd.name
        labels = load_labels(subj)
        fall_tasks = {t for t, _ in labels}
        for p in sorted(sd.glob("S*T*R*.csv")):
            m = re.match(r"S(\d+)T(\d+)R(\d+)", p.stem)
            if not m:
                continue
            task, rep = int(m.group(2)), int(m.group(3))
            try:
                acc, gyr = load_lab_csv(p)
            except Exception as e:
                print("skip", p.name, e)
                continue
            f = features8(acc, gyr, FS, WIN, STRIDE, MA_N)
            if f is None:
                continue
            is_fall = (task, rep) in labels
            if subj in TRAIN_SUBJ:
                if is_fall:
                    onset_f, impact_f = labels[(task, rep)]
                    t_on, t_im = (onset_f + 1) / FS, (impact_f + 1) / FS
                    pos = (f["t"] >= t_on) & (f["t"] <= t_im)
                    neg = f["t"] < t_on                 # pre-onset is normal
                    sel = pos | neg          # post-impact windows excluded
                    train["X"].append(f["F"][sel])
                    train["y"].append(pos[sel].astype(np.int8))
                    n_train_falls += 1
                elif task not in fall_tasks:
                    train["X"].append(f["F"])
                    train["y"].append(np.zeros(len(f["F"]), dtype=np.int8))
                    n_train_adls += 1
            else:
                if is_fall:
                    onset_f, impact_f = labels[(task, rep)]
                    test["falls"].append({
                        "t": f["t"], "F": f["F"], "subj": subj, "task": task,
                        "t_on": (onset_f + 1) / FS,
                        "t_im": (impact_f + 1) / FS})
                elif task not in fall_tasks:
                    test["adls"].append({"t": f["t"], "F": f["F"],
                                         "subj": subj, "dur": f["dur"]})
    X = np.vstack(train["X"])
    y = np.concatenate(train["y"])
    print(f"lab train: {n_train_adls} ADL + {n_train_falls} fall trials, "
          f"{len(y)} windows ({int(y.sum())} positive)")
    print(f"lab test:  {len(test['adls'])} ADL + {len(test['falls'])} falls, "
          f"{sum(t['dur'] for t in test['adls']) / 3600:.2f} ADL hours")
    return X, y, test


def eval_lab(test, sc_adl, sc_fall, thr):
    fa, hours = 0, 0.0
    for tr, s in zip(test["adls"], sc_adl):
        fa += len(alarm_events(tr["t"], s, thr, LATCH))
        hours += tr["dur"] / 3600.0
    hits = lead150 = 0
    leads, per_fall = [], []
    for tr, s in zip(test["falls"], sc_fall):
        ev = alarm_events(tr["t"], s, thr, LATCH)
        good = ev[(ev >= tr["t_on"]) & (ev <= tr["t_im"])]
        lead = float(tr["t_im"] - good[0]) if good.size else None
        per_fall.append({"subj": tr["subj"], "task": tr["task"],
                         "lead": lead})
        if lead is not None:
            hits += 1
            leads.append(lead)
            lead150 += lead >= LEAD_REQ
    nf = len(test["falls"])
    return ({"fa_per_hr": fa / hours, "sens": hits / nf,
             "sens_lead150": lead150 / nf,
             "lead_med": float(np.median(leads)) if leads else None,
             "lead_p10": float(np.percentile(leads, 10)) if leads else None},
            per_fall)


# ---------------------------------------------------------------------------
# OnField streaming: accumulate FA counts for every (detector, threshold)
# ---------------------------------------------------------------------------
def onfield_fa(det_fns, grids, extra_thr):
    """grids: {det: array of thresholds}; extra_thr: {det: [named thr,...]}
    Returns per-detector arrays of event counts + total hours."""
    counts = {d: np.zeros(len(grids[d]), dtype=np.int64) for d in grids}
    extra_counts = {d: np.zeros(len(extra_thr[d]), dtype=np.int64)
                    for d in extra_thr}
    hours = 0.0
    files = sorted(FIELD.glob("*/*.csv"))
    for i, p in enumerate(files):
        try:
            df = pd.read_csv(p, usecols=FIELD_COLS + ["type"])
        except Exception as e:
            print("skip", p.name, e)
            continue
        df = df[df["type"] == 1]          # type 2 = all-zero padding packets
        acc = df[FIELD_COLS[:3]].to_numpy(np.float32) * ACC_S
        gyr = df[FIELD_COLS[3:]].to_numpy(np.float32) * GYR_S
        del df
        f = features8(acc, gyr, FS, WIN, STRIDE, MA_N)
        if f is None:
            continue
        hours += f["dur"] / 3600.0
        for d in grids:
            s = det_fns[d](f["F"])
            for j, thr in enumerate(grids[d]):
                counts[d][j] += len(alarm_events(f["t"], s, thr, LATCH))
            for j, thr in enumerate(extra_thr[d]):
                extra_counts[d][j] += len(alarm_events(f["t"], s, thr, LATCH))
        print(f"  onfield {i + 1}/{len(files)} {p.name}: "
              f"{f['dur'] / 3600:.2f} h  (total {hours:.1f} h)")
    return counts, extra_counts, hours


def main():
    warnings.filterwarnings("ignore")
    results = {"meta": {
        "dataset": "UNIVRFall (Turetta et al. 2026), CC-BY 4.0, "
                   "Zenodo 10.5281/zenodo.18346755",
        "fs": FS, "win_s": WIN / FS, "stride_s": STRIDE / FS,
        "ma_s": MA_N / FS, "fa_target": FA_TARGET,
        "train_subjects": sorted(TRAIN_SUBJ)}}

    # ---------------- A. within-dataset lab ---------------------------------
    X, y, test = collect_lab()
    fns_lab, _ = fit_detectors(X, y)
    with open(ROOT / "models" / "sisfall_models_win30.pkl", "rb") as fh:
        sis = pickle.load(fh)
    fns_sis = score_fns(sis["models"])

    families = {"lab-trained": fns_lab, "sisfall-trained": fns_sis}
    results["lab"] = {}
    sc_cache = {}
    for fam, fns in families.items():
        results["lab"][fam] = {"curves": {}, "ops": {}}
        for name in DETECTOR_NAMES:
            sc_adl = [fns[name](tr["F"]) for tr in test["adls"]]
            sc_fall = [fns[name](tr["F"]) for tr in test["falls"]]
            sc_cache[(fam, name)] = (sc_adl, sc_fall)
            if fam == "lab-trained":
                grid = threshold_grid(fns[name](X))
            else:
                base = threshold_grid(np.concatenate(
                    [s for s in sc_adl + sc_fall]))
                op = sis["ops"].get(name)
                grid = (np.unique(np.append(base, op["thr"]))
                        if op else base)
            cv = []
            for thr in grid:
                m, _ = eval_lab(test, sc_adl, sc_fall, float(thr))
                m["thr"] = float(thr)
                cv.append(m)
            results["lab"][fam]["curves"][name] = cv
            results["lab"][fam]["ops"][name] = ops_point(cv, FA_TARGET)
        print(f"[{fam}]")
        for name in DETECTOR_NAMES:
            op = results["lab"][fam]["ops"][name]
            if op:
                print(f"  {name:16s} @<={FA_TARGET:.0f} FA/h(lab): "
                      f"sens={op['sens']:.2f} "
                      f"sens150={op['sens_lead150']:.2f} "
                      f"lead_med={op['lead_med'] * 1000:.0f} ms")
            else:
                print(f"  {name:16s} @<={FA_TARGET:.0f} FA/h(lab): unreachable")

    # transfer at the exact SisFall operating thresholds
    results["transfer_at_sisfall_op"] = {}
    for name in DETECTOR_NAMES:
        op = sis["ops"].get(name)
        if not op:
            continue
        sc_adl, sc_fall = sc_cache[("sisfall-trained", name)]
        m, _ = eval_lab(test, sc_adl, sc_fall, op["thr"])
        m["thr"] = op["thr"]
        m["sisfall_op"] = op
        results["transfer_at_sisfall_op"][name] = m
        print(f"transfer@SisFall-op {name:16s}: sens={m['sens']:.2f} "
              f"lab FA/h={m['fa_per_hr']:.1f}")

    # ---------------- C. OnField false alarms -------------------------------
    # grid per (family, detector): reuse lab curve thresholds (subsampled)
    grids, extras, fnmap, extra_names = {}, {}, {}, {}
    for fam, fns in families.items():
        for name in DETECTOR_NAMES:
            key = f"{fam}|{name}"
            cv = results["lab"][fam]["curves"][name]
            thr_all = np.array([c["thr"] for c in cv])
            grids[key] = thr_all[::3]                 # ~50 thresholds
            fnmap[key] = fns[name]
            ex, exn = [], []
            op = results["lab"][fam]["ops"][name]
            if op:
                ex.append(op["thr"])
                exn.append("lab_op")
            if fam == "sisfall-trained" and sis["ops"].get(name):
                ex.append(sis["ops"][name]["thr"])
                exn.append("sisfall_op")
            extras[key] = ex
            extra_names[key] = exn
    print("streaming OnField ...")
    counts, extra_counts, hours = onfield_fa(fnmap, grids, extras)
    results["onfield"] = {"hours": hours, "curves": {}, "at_ops": {}}
    for key in grids:
        results["onfield"]["curves"][key] = [
            {"thr": float(t), "fa_per_hr": float(c / hours)}
            for t, c in zip(grids[key], counts[key])]
        results["onfield"]["at_ops"][key] = {
            nm: float(c / hours)
            for nm, c in zip(extra_names[key], extra_counts[key])}
    print(f"OnField total: {hours:.1f} h")
    for key, d in results["onfield"]["at_ops"].items():
        for nm, v in d.items():
            print(f"  {key:34s} {nm:10s}: {v:7.1f} FA/h on-site")

    (ROOT / "results" / "univrfall_results.json").write_text(
        json.dumps(results, indent=1))

    # ---------------- figures ------------------------------------------------
    colors = {"rate threshold": "#888888", "linear 2f": "#c0392b",
              "logistic 2f": "#e67e22", "linear 8f": "#1e8449",
              "logistic 8f": "#2471a3"}
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for a, fam in zip(ax, ["lab-trained", "sisfall-trained"]):
        for name in DETECTOR_NAMES:
            cv = results["lab"][fam]["curves"][name]
            pts = sorted((c["fa_per_hr"], c["sens"]) for c in cv
                         if c["fa_per_hr"] < 400)
            if pts:
                a.plot([p[0] for p in pts], [p[1] for p in pts], "-",
                       lw=1.4, color=colors[name], label=name)
        a.set_xscale("symlog", linthresh=1)
        a.set_xlabel("false alarms per hour (lab ADLs)")
        a.set_title(fam, fontsize=11)
        a.grid(alpha=0.3)
        a.axvline(FA_TARGET, color="k", ls=":", lw=1)
    ax[0].set_ylabel("fall sensitivity (alarm in [onset, impact])")
    ax[0].legend(fontsize=8)
    fig.suptitle("UNIVRFall held-out lab subjects, window = 0.15 s",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "univr_sens_vs_fa.png", dpi=160)

    # scripted vs field FA at the lab operating points
    labels, scripted, field = [], [], []
    for fam in families:
        for name in DETECTOR_NAMES:
            op = results["lab"][fam]["ops"][name]
            if not op:
                continue
            key = f"{fam}|{name}"
            fa_f = results["onfield"]["at_ops"][key].get("lab_op")
            if fa_f is None:
                continue
            labels.append(f"{name}\n({fam.split('-')[0]})")
            scripted.append(op["fa_per_hr"])
            field.append(fa_f)
    if labels:
        xx = np.arange(len(labels))
        fig2, ax2 = plt.subplots(figsize=(1.1 + 1.25 * len(labels), 4.4))
        ax2.bar(xx - 0.2, scripted, 0.4, color="#7f8c8d",
                label="scripted lab ADLs")
        ax2.bar(xx + 0.2, field, 0.4, color="#8e44ad",
                label=f"construction site ({hours:.0f} h)")
        ax2.set_xticks(xx, labels, fontsize=8)
        ax2.set_ylabel("false alarms per hour")
        ax2.set_title("False-alarm rate: scripted ADLs vs real worksite, "
                      "same thresholds", fontsize=11)
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(fontsize=9)
        fig2.tight_layout()
        fig2.savefig(ROOT / "figures" / "fa_scripted_vs_field.png", dpi=160)
    print("done.")


if __name__ == "__main__":
    main()
