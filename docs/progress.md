# Progress

## Done (all numbers from files in `outputs/`; details in `docs/decisions.md`)
- Phases 1–2: AUTSL pipeline, landmark cache, M0, demo vocabulary (D-12/D-13), M1 frozen (D-14).
- TİD Studio UI + streaming extractor (teammate, 65bb3e3) merged to main.
- **O3 (D-15):** streaming verified (RT-04 repeated, identical features); post-stop delay median 0.06 s / p95 0.07 s
  (benchmark), live median 0.14 s / p95 0.30 s (D-20). Met.
- **O5 (D-17, D-19):** `scripts/robustness.py` (missing hands, noise, mirroring); mitigation = hand-dropout
  augmentation. Rule fixed beforehand: not adopted on the benchmark (−1.1/−1.3 pp clean val), adopted for the demo
  model. Confirmed once on test. Met.
- **Freeze (D-16, D-18):** `docs/targets.md`, 120-trial allocation, frozen demo run
  `runs_demo/20261214-170754_m0_full_s0_hd20`. Webcam-dev session skipped (cut order).
- **O1/O2 (D-19):** 3 seeds each, AUTSL test once: M0 0.906 ± 0.024, M1 0.923 ± 0.006 macro-F1; M1 12% of M0's
  params, comparable performance, more stable. O1 and O2 met.
- **O4 (D-20):** 120 trials, top-1 0.617 (95% CI 0.52–0.70); target 75% not met. Offline-to-live gap 35 pp
  (test 0.971). Failure analysis done; deviations from D-16 documented.

## Known problems / open
- O4 below target: sevmek, yok, maşallah, olmaz fail live for both signers (execution vs AUTSL + framing).
- PRE-06 mirroring check not done (mirroring stays off).
- README does not yet list the new scripts (latency_benchmark, robustness, evaluate_test).
- Studio: the final sessions were run as "Custom" sessions; the Final-block option works but was not used.

## Next step
Gantt task 7 done: `docs/results_verification.md`, `docs/previous_project.md/comparison.md`.
Gantt task 8: report, poster, demo video.
