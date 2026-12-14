# Turkish Sign Language recognition: Engineering Project I

Signer-independent isolated TİD recognition on a fixed 20-class subset of AUTSL,
using MediaPipe hand and upper-body pose landmarks. Spec: `PROJECT_REQUIREMENTS.md`.
Decisions: `docs/decisions.md`. Current status and next step: `docs/progress.md`.

A fresh clone contains only code, configs and docs. The dataset (`data/`), landmark cache, manifests and
trained runs (`outputs/`) are gitignored, so they are rebuilt with the steps below (download ~13 GB,
landmark extraction ~65 min, each training run a few minutes). Run paths in `docs/` refer to the original
machine; your own runs get new timestamped folder names.

## Environment (macOS, Python 3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # exact versions: requirements-lock.txt
pip install -e .
```

## Dataset placement

```bash
bash scripts/download_autsl.sh data   # ~13 GB, resumable; verifies SHA-256 and every zip member
```

This creates `data/raw/AUTSL/{train,val,test}/*_color.mp4` and the label CSVs. The location
is set by `data_root` in `configs/default.yaml`.

## Preprocessing (Phase 1)

```bash
python scripts/class_availability.py --data-root data/raw/AUTSL   # docs/class_availability.md
python scripts/select_classes.py      # configs/classes.yaml (run once; refuses to overwrite)
python scripts/prepare_dataset.py     # outputs/manifest.csv; asserts signer-disjoint splits
python scripts/dataset_stats.py       # docs/dataset_stats.md
python scripts/inspect_clips.py       # optional: 50-clip MediaPipe inspection -> outputs/inspect/
pytest -q
```

## Landmarks, training, demo (Phase 2)

```bash
python scripts/extract_landmarks.py --workers 4               # ~65 min on an M1; resumable
python -m tsl.train --model m0 --subset smoke --seed 0         # 10-class smoke test
python -m tsl.train --model m0 --subset full --seed 0          # 20 classes; val metrics only
python -m tsl.train --model m1 --subset full --seed 0          # M1 BiGRU + attention, frozen config (D-14)
python -m tsl.realtime --list-cameras
python -m tsl.realtime --run outputs/runs/<run> --camera 1     # Space = record, q = quit
python -m tsl.realtime --run outputs/runs/<run> --video data/raw/AUTSL/<clip>   # RT-04 check
```

The webcam input is flipped before MediaPipe by default (`demo.flip_input`, D-08).

## Demo vocabulary (separate from the benchmark, D-12)

```bash
python scripts/prepare_dataset.py --config configs/demo.yaml             # outputs/manifest_demo.csv
python scripts/extract_landmarks.py --config configs/demo.yaml --workers 4   # only uncached clips
python -m tsl.train --config configs/demo.yaml --model m0 --subset full --seed 0   # -> outputs/runs_demo/
python -m tsl.train --config configs/demo.yaml --model m1 --subset full --seed 0   # demo M1
python -m tsl.realtime --run outputs/runs_demo/<run> --camera 1
```

## Logged live evaluation (O4, LIVE-01..05)

```bash
python scripts/show_sign.py                      # watch reference clips first (menu)
python -m tsl.realtime --run outputs/runs_demo/<run> --camera 1 --eval --signer jacques --condition bright --reps 2
python scripts/live_report.py outputs/live/<session> [more sessions]   # accuracy, F1, confusion, latency
```

## Localhost Web Studio & Desktop App Icon

Launch the browser-based recognition, diagnostics timeline, reference sign player, and controlled evaluation studio (`http://127.0.0.1:8420`):

```bash
pip install fastapi "uvicorn[standard]"   # optional: falls back to Python stdlib HTTP if omitted
python -m tsl.server                      # auto-loads outputs/runs_demo/ (or sandbox mode if no runs exist)
```

Generate and install a clickable desktop / app-menu icon (`TID Studio.app` on macOS, `.desktop` on Linux, windowless `.lnk` on Windows):

```bash
python scripts/install_launcher.py --desktop
```

`ui/dist/` is pre-built, so Node.js is not required to run the studio. To edit and rebuild the React + TypeScript frontend:

```bash
npm --prefix ui install
npm --prefix ui run build
```

## Latency, robustness and the one-time test evaluation (O1–O3, O5)

```bash
python scripts/latency_benchmark.py --run outputs/runs_demo/<m0 run> outputs/runs_demo/<m1 run>   # EVAL-07 -> outputs/latency/
python scripts/robustness.py --run outputs/runs/<run> [more runs]             # ROB-01 on validation -> outputs/robustness/
python -m tsl.train --model m1 --subset full --seed 0 --hand-dropout 0.2      # mitigation: hand-dropout augmentation (D-17)
# after the design freeze only (D-18); the script refuses to evaluate a run twice:
python scripts/evaluate_test.py --name benchmark --run outputs/runs/<m0 s0..s2> outputs/runs/<m1 s0..s2>
python scripts/robustness.py --split test --run outputs/runs/<run>
```

Final webcam blocks (D-16): in TİD Studio choose Evaluate → Session → "Final block 1–4" (30 trials each), or
`python -m tsl.realtime --config configs/demo.yaml --run <frozen run> --eval --signer <name> --condition <c> --reps 1 --extras 9 --block <k>`.
Results against the targets: `docs/results_verification.md`; previous work: `docs/previous_project.md/comparison.md`.
