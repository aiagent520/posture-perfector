# Posture Perfector: a safety system that lets go

Code, results, and paper for the Posture Perfector project: a simulated posture-correction
wearable whose core safety feature is *releasing* its forces when the wearer's arm motion
turns violent (a "flail"), plus a full evaluation study and a redesigned v2 safety layer.

The paper (`study/paper/paper.pdf`) re-evaluates the original camp-built detector with a
held-out protocol, tests the same feature family on two real body-worn IMU fall datasets
(SisFall and UNIVRFall), and builds a redesigned detector (v2) with calibrated thresholds,
a rate guard, and sensor-fault tolerance.

## Repository layout

```
posture_perfector_simulation.py   # original simulation: physics, detector, devices, scenarios
posture_perfector_v2.py           # redesigned v2 safety layer + full train/calibrate/test pipeline
study/
  scripts/
    sim_study.py                  # held-out simulation study of the original detector (RQ1)
    fd_common.py                  # shared feature extraction / event scoring for real datasets
    sisfall_study.py              # SisFall study: pre-impact detection (RQ2)
    univrfall_study.py            # UNIVRFall study: lead times, transfer, field FA rates (RQ3-RQ4)
  results/                        # JSON outputs of all four studies
  figures/                        # all paper figures (PNG)
  models/                         # pickled fitted detectors
  paper/                          # paper.tex + compiled paper.pdf
  data/                           # (empty; place downloaded datasets here - see below)
```

## Requirements

Python 3.10+ with `numpy`, `scipy`, `matplotlib`, `scikit-learn`.

```
pip install numpy scipy matplotlib scikit-learn
```

## Running

Everything that does **not** need external data:

```
python posture_perfector_simulation.py   # original demo: scenario plots + training + live run
python posture_perfector_v2.py           # v2 pipeline: train, calibrate, held-out test,
                                         # fault injection, closed-loop demo (~30 s)
python study/scripts/sim_study.py        # held-out study of the original detector
```

The real-data studies need the datasets (not included; ~3.6 GB total):

- **SisFall** — A. Sucerquia, J. D. López, J. F. Vargas-Bonilla, "SisFall: A fall and
  movement dataset," *Sensors* 17(1):198, 2017. Extract to `study/data/SisFall_dataset/`.
- **UNIVRFall** — C. Turetta, M. T. Ali, F. Demrozi, G. Pravadelli, "UNIVRFall" (IEEE
  PerCom Workshops 2026). Zenodo, doi:10.5281/zenodo.18346755. Extract to
  `study/data/UniVrFall_Dataset/` (with `laboratory/` and `OnField/` subfolders).

Then:

```
python study/scripts/sisfall_study.py    # writes results/sisfall_results.json
python study/scripts/univrfall_study.py  # writes results/univrfall_results.json
```

Pre-computed outputs of every study are already committed under `study/results/`,
`study/figures/`, and `study/models/`, so nothing needs to be re-run to inspect the numbers
behind the paper.

## Headline results

- **Held-out simulation:** the shipped 0.55 threshold produced 87.5 false alarms/hour;
  calibrated to a ≤5 FA/h budget, the original 2-feature detector reaches 0.60 event
  sensitivity at 171 ms median latency. Shrinking the raw window 150→50 samples cuts
  latency to 112 ms at the same budget.
- **Real falls:** the 2-feature family catches 4–5% (SisFall) / 38% (UNIVRFall) of falls
  pre-impact at ≤5 FA/h; 8 features lift this to 31% / 54%, but median warning time stays
  at 60–70 ms and at most 11% of falls are caught within the device's 150 ms requirement.
- **v2 safety layer (simulation):** matched sensitivity to calibrated v1 at ~30% lower
  latency (122 vs 175 ms median, 2.5 FA/h), plus 100% detection of injected sensor faults
  within 1–49 ms; the original detector raised 34 spurious alarms on zeroed sensors and
  was blind to NaN/frozen faults.

See the paper for the full protocol, tables, and caveats.

## Provenance

The original simulation was built at a robotics & AI summer camp; the study scripts, the
v2 layer, and the paper came after. `posture_perfector_simulation.py` is the camp-era file
unchanged except for its filename.
