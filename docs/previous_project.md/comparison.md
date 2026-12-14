# Previous work (TÜBİTAK 2209-A prototype) vs Project I (spec §1, §13)

Date: 2026-12-14. Sources for the previous prototype: its final report (`end_of_project_report.md` in this folder,
dated 17/07/2026), the signed EE4297 proposal, and the prototype's code and data (`isolated sign language.zip`:
`Action Detection Refined.ipynb`, `MP_Data/`, `saved_models/tsl_model_metadata.json`, the saved `.venv`).
Values that could not be found are written `UNKNOWN`; nothing is guessed. Project I sources are `docs/decisions.md`
and `outputs/`.

**Read this first**
- The previous results are **not** a controlled comparison to Project I's results: vocabulary, signers, data,
  split and protocol all differ.
- **Letter recognition is not carried over** into Project I.
- The controlled comparison is **M0 (the previous CNN-LSTM architecture, retrained) vs M1** under the Project I
  protocol (D-10, D-19).
- Report-vs-evidence discrepancies are listed in section 3.

## 1. Phase 0 table (previous prototype)

| Item | Previous prototype | Source |
|---|---|---|
| Vocabulary / number of classes | Word model: **8 classes** in the collected data (`adim`, `benim`, `iloveyou`, `merhaba`, `ne`, `sağol`, `senin`, `soru`). The report lists 5 words/phrases (merhaba, benim, adım, senin adın ne, soru) and 4 letters (J, A, C, K); the proposal says "4 fingerspelled letters and 7 words". A separate letter model has 29 classes (TİD alphabet); the live letter demo used 3 (J, A, C). | notebook cell 52 output; `MP_Data/` folders; report; `tsl_model_metadata.json`; notebook cell 76 |
| Number of signers | UNKNOWN (no signer information in the data or code; self-recorded custom dataset) | `MP_Data/` structure |
| Clips per class | Words: **30 sequences × 30 frames** per class (8 × 30 × 30 = 7,200 saved frame files). Letters: 547 samples in total for 29 letters | notebook cells 8, 48; `MP_Data/` (7,200 `.npy`); `tsl_model_metadata.json` |
| Split method | **Random**, not signer-independent. Words: `train_test_split(test_size=0.05, stratify, random_state=42)`. Letters: 437 train / 110 validation | notebook cell 54; `tsl_model_metadata.json` |
| Reported metric and the split it was measured on | Words: **no numeric metric** in the report; the notebook's evaluation cells have no saved output. Letters: validation accuracy **0.473** (29 classes, random split) | report; notebook (9 of 72 code cells executed); `tsl_model_metadata.json` |
| Framework and versions | TensorFlow 2.19.0 / Keras 3.10.0, MediaPipe 0.10.21, OpenCV 4.8.1.78, scikit-learn 1.3.0, NumPy 1.26.4, Python 3.12.8 (saved `.venv`). The report also names Google Cloud with an NVIDIA T4 GPU. gTTS for speech | saved `.venv`; report |
| Feature definition | MediaPipe Holistic per frame, raw image coordinates without normalisation: pose 33 × (x, y, z, visibility) + face 468 × (x, y, z) + 2 hands × 21 × (x, y, z) = **1,662 values**, zeros when not detected; 30 frames per sample (30 × 1,662). Letters: hands only, 126 values | notebook cell 6 (`extract_keypoints`), cell 69 |

## 2. Aspect | Previous | Project I | Evidence

| Aspect | Previous prototype | Project I | Evidence |
|---|---|---|---|
| Task | Isolated words + letters from a custom set; report frames it as "continuous" recognition | Isolated TİD signs; continuous recognition out of scope | spec §3 |
| Data | Self-recorded, 8 word classes, 30 samples each, signers UNKNOWN | AUTSL: 20-class benchmark (2,513 train / 393 val / 335 test clips; 43 signers: 31 / 6 / 6) + separate 21-sign demo vocabulary | `docs/dataset_stats.md`, D-02, D-12 |
| Split | Random 95/5 (words) | Official AUTSL split, **signer-disjoint** (asserted in code and tests) | D-01, `tests/test_data.py` |
| Features | 1,662 raw coordinates incl. 468 face points, no normalisation | 100 values per frame: hands + 7 upper-body pose points, shoulder-centred and shoulder-width scaled, presence flags; resampled to 48 frames | D-05, `src/tsl/features.py` |
| Preprocessing reproducibility | Notebook, mostly unexecuted; unpinned `pip install` | Scripted pipeline, landmark cache (3,241 clips, 0 failures), pinned versions, every run stores config, seed, versions, git commit and hashes | README, EVAL-05 artefacts in `outputs/runs/` |
| Model | Report: CNN-LSTM. Saved logs: stacked LSTM (see section 3) | M0 = the previous CNN-LSTM re-implemented layer for layer (561,236 params); M1 = BiGRU + attention (66,453 params) | D-10, D-14 |
| Evaluation | No numeric word metric; letters 0.473 val accuracy (random split) | 3 seeds, test split evaluated once: macro-F1 M0 0.906 ± 0.024, M1 0.923 ± 0.006; per-class, per-signer, confusion matrices | D-19, `outputs/test/` |
| Controlled model comparison | None | M0 vs M1 under one protocol: comparable performance, M1 with 12% of the parameters and more stable across seeds | D-19, `docs/results_verification.md` |
| Real-time operation | Live webcam demo with TTS; latency not measured | Streaming push-to-record (MediaPipe during recording); stop → prediction median 0.06 s offline, 0.14 s live, CPU only | D-15, D-20 |
| Live verification | Demo video only | 120 logged webcam trials, 2 signers × 2 conditions, frozen model: 61.7% top-1 (95% CI 52–70%); offline-to-live gap 35 pp quantified and analysed | D-20 |
| Robustness | Not studied | Missing hands, noise, mirroring, lighting, signer differences; hand-dropout mitigation evaluated with a rule fixed beforehand | D-17, D-19 |
| Application | Python notebook demo + gTTS | TİD Studio (local web app): recognition, per-frame diagnostics, reference-sign player, logged evaluation | `src/tsl/server.py`, `ui/` |
| Text-to-speech | Yes (gTTS) | Not included (stretch, RT-07) | spec §16 |
| Letters (fingerspelling) | Yes (29-class model, 3-letter live demo) | Not carried over | spec §1 |

## 3. Report vs evidence discrepancies

- **Model:** the report names a CNN-LSTM as the chosen model, but in the saved notebook the CNN-LSTM cell was never
  executed; the only training logs on disk (`Logs/expanded_model/`, 2025-07-01) belong to the stacked-LSTM model
  (D-10). Project I therefore retrains the CNN-LSTM *architecture* as M0 instead of claiming it was deployed.
- **Vocabulary:** report (5 words/phrases + 4 letters), proposal (7 words + 4 letters) and data (8 word classes,
  including `iloveyou`) disagree. The report says "3 letters" but lists 4 (J, A, C, K); the live letter demo used 3.
- **Recordings:** the report describes "30 video recordings of 30 seconds" per word; the code records 30 sequences of
  30 frames (about 1 s each at 30 fps).
- **Results:** the report states that the system recognises the selected signs in real time, but gives no accuracy;
  no word-model metric is saved.

## 4. Claims Project I can make (and cannot)

- **Can:** a standardised multi-signer benchmark with signer-independent evaluation; reproducible preprocessing and
  feature cache; a controlled baseline (the previous architecture) vs an efficient model; systematic metrics;
  streaming real-time operation with measured latency; a controlled webcam evaluation and robustness analysis.
- **Cannot:** that Project I is "more accurate than the TÜBİTAK prototype" (no common test set or protocol); that it
  covers the prototype's letters or speech output; that the live system generalises to signers beyond the two
  team members.
