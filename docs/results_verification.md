# Results verification against the targets (Gantt task 7, spec §2 / §12)

Date: 2026-12-14. Targets: `docs/targets.md` (written before any test evaluation and before the final webcam session).
Every number below is read from a saved file in `outputs/`; the decision entries in `docs/decisions.md` give the commands.
Targets are goals, not pass/fail gates (EVAL-10). Internal targets are listed for the team only and are not promises in
the report.

## 1. Commitments O1–O5

| ID | Measure | Official target | Result | Official target met? | Internal target | Evidence |
|---|---|---|---|---|---|---|
| O1 | Mean AUTSL test macro-F1, 20-class benchmark, 3 seeds (n = 335 test clips) | ≥ 0.90 | M0 **0.906 ± 0.024**; M1 **0.923 ± 0.006** | **Yes** (both) | ≥ 0.93: no (M1 0.923) | `outputs/test/summary_benchmark.json`, D-19 |
| O2a | M1 parameters vs M0 | ≤ 1/3 of 561,236 (≤ 187,078) | 66,453 = **11.8%** of M0 | **Yes** | n/a | `outputs/test/summary_benchmark.json` |
| O2b | M1 mean test macro-F1 vs M0 | within ~2 pp | M1 − M0 = **+1.7 pp**; per seed 0.930 / 0.920 / 0.920 vs 0.933 / 0.885 / 0.901 | **Yes** | within 1 pp: no (+1.7 pp, i.e. higher) | as above |
| O3 | Stop → displayed prediction, MacBook Air M1, CPU only | median ≤ 0.5 s, p95 ≤ 1.0 s | benchmark (30 replayed clips): M0 **0.059 / 0.065 s**, M1 **0.060 / 0.071 s**; live (120 trials, real camera): **0.14 / 0.30 s** | **Yes** | median ≤ 0.3 s: yes | `outputs/latency/20261214-164838/latency.json`, `outputs/live/report_final_120.json`, D-15, D-20 |
| O4 | Top-1 over 120 controlled webcam trials, 21-sign demo vocabulary, frozen demo model | ≥ 75% | **61.7%** (74/120, exact 95% CI 52–70%), macro-F1 0.576 | **No** | ≥ 85%: no | `outputs/live/report_final_120.json`, D-20 |
| O4 | Offline-to-live gap (EVAL-11) | reported | AUTSL test 97.1% → live 61.7%: **35 pp** | reported | n/a | `outputs/test/20261214-170754_m0_full_s0_hd20.json`, D-20 |
| O5 | Robustness analysis + mitigation | analysis + ≥ 1 mitigation evaluated | missing hands, noise, mirroring (val + test), lighting (live), signers (per-signer); hand-dropout augmentation evaluated with a pre-set adoption rule | **Yes** | mirrored gap ≤ 3 pp: not applicable (mirroring off, PRE-06) | `outputs/robustness/`, D-17, D-19 |

### Statements per commitment

- **O1.** Both models reach the official target on unseen AUTSL signers. Validation → test drop of ~4–6 pp
  (validation macro-F1 means: M0 0.969, M1 0.960), the expected cost of new signers.
- **O2 (EVAL-08 wording).** "M1 achieves comparable performance with 12% of M0's parameters." Its mean is 1.7 pp
  higher and its seed-to-seed spread is 4× smaller (std 0.006 vs 0.024), but the ranges overlap (M0 seed 0 is the
  best single run), so no "M1 is better" claim and no significance claim.
  - Training cost (same machine, early stopping): mean 230 s (M0) vs 492 s (M1). M1's mean is inflated by its
    seed-0 run from October (1,100 s, 10.9 s/epoch); seeds 1–2 ran at 3.2–3.5 s/epoch vs M0's 2.9–4.1 s/epoch,
    i.e. comparable per-epoch cost.
  - Inference latency: compiled forward pass M0 2.1 ms vs M1 3.3 ms per window (demo models, same architectures);
    M1 is smaller but **not faster** on this CPU (sequential GRU vs parallel convolutions). Both are negligible
    next to MediaPipe (47 ms per frame).
- **O3.** Met with a wide margin offline and live. MediaPipe limits the recording loop to ~20 fps (benchmark) and
  ~14 fps (Studio), so no 30 fps claim (RT-08). Caveat: O3 was measured on the day `docs/targets.md` was written,
  before the file existed; the live figure from the final session is the held-out confirmation.
- **O4.** Not met. Reported as "controlled real-time webcam evaluation: two non-validated signers, reference machine".
  - By signer: guney 0.63, jacques 0.60. By condition: bright 0.65, dim 0.58 (60 trials each; the difference is
    within the uncertainty). No-hand / failed trials: 0.
  - Signs that failed live but not offline: sevmek 0/7, yok 0/7, maşallah 1/6, olmaz 1/5, türkiye 2/6.
    Perfect live: duvar, ocak, pantolon, pencere, teşekkür, yatak.
  - Diagnosis (D-20): logging verified by re-scoring; all four demo models score 0.56–0.62 on the same recordings,
    so it is not a model choice; recordings differ from AUTSL (hands visible in ~50% of frames vs 86–90%, a wrist
    below the image in 38% of frames, reflective glass background in both conditions); the same signs fail for both
    signers in both conditions, which points to sign execution and camera framing vs the AUTSL signers.
  - Deviations: extras recorded in a second sitting as the first 9 signs of each block's seeded order; 4–7 trials
    per sign instead of 5–6; 3 aborted starts excluded (D-20).
- **O5.** Done. Missing hands degrade gradually; noise has no meaningful effect; mirroring is the largest synthetic
  weakness. Hand-dropout (p = 0.2) flattens the missing-hand curve for all models (e.g. benchmark M1 at 50% missing:
  0.79 → 0.87 on test) but costs 2–3 pp clean test accuracy on the benchmark, so by the rule fixed beforehand it was
  adopted only for the demo model (clean test 0.948 → 0.971). Missing hands explain few AUTSL test errors (frames
  without a hand: 0.033–0.035 correct vs 0.034–0.051 wrong clips).

## 2. Acceptance criteria (spec §12)

| # | Criterion | Status | Evidence / note |
|---|---|---|---|
| 1 | 20 classes and selection rule in `configs/classes.yaml`; statistics by script | Done | `docs/dataset_stats.md`, D-02 |
| 2 | Tests pass, incl. signer disjointness on the real manifest | Done | `pytest -q`: 28 passed (2026-12-14) |
| 3 | Extraction + caching; failure and hand-detection rates reported | Done | 3,241/3,241 clips, 0 failures, L 0.86 / R 0.90 |
| 4 | Every decision recorded; README reproduces the pipeline | Done | `docs/decisions.md` D-01…D-20; README (new scripts to be added) |
| 5 | O1: 3 seeds each, EVAL-05 artefacts, test exported once, targets first | Done | D-19; `docs/targets.md` |
| 6 | O2: EVAL-08 statement with params, training time, forward latency | Done | section 1 above |
| 7 | O3: streaming implemented, RT-04 repeated, latency per EVAL-07 | Done | D-15 |
| 8 | O4: LIVE-01…05 with offline-to-live gap | Done, target not met | D-20 (with deviations) |
| 9 | O5: ROB-01…03, ≥ 1 mitigation evaluated | Done | D-17, D-19 |
| 10 | `docs/previous_project.md/` Phase 0 table + comparison | Done | `docs/previous_project.md/comparison.md` |
| 11 | Final report, poster, demo (application and video) | Open | Gantt task 8 (21 Dec – 3 Jan) |

## 3. Limitations to state in the report (EVAL-09)

- 20/21-sign subsets of AUTSL; test results come from AUTSL's few test signers (per-signer accuracies in
  `outputs/test/<run>.json`).
- The webcam evaluation uses two non-validated signers (the team), one room and one camera; 120 trials give a 95%
  interval of about ±9 pp. It is not a user study and not evidence of broad signer generalisation.
- Single-seed evidence behind the mitigation decision (D-17); the ±1 pp clean differences may partly be seed noise.
- The webcam-development session was skipped (cut order), so no live data informed any design choice.
- Mirroring was not made safe (PRE-06 check not done), so left-handed signing is not supported.
