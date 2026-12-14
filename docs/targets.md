# Targets (EVAL-10)

Written 2026-12-14, before any test-split evaluation and before the final webcam session.
Copied from `PROJECT_REQUIREMENTS.md` §2 (spec v0.3, signed proposal). They are goals, not pass/fail gates, and may be
revised once (any revision is dated here). Internal targets are never presented as promises in the report.

| ID | Measure | Official target | Internal target |
|---|---|---|---|
| O1 | Mean AUTSL test macro-F1, 20-class benchmark, 3 seeds | ≥ 0.90 | ≥ 0.93 |
| O2 | M1 parameters vs M0 (561,236) | ≤ 1/3 (≤ 187,078) | — |
| O2 | M1 mean test macro-F1 vs M0 | within ~2 pp | within 1 pp |
| O3 | Stop → displayed prediction, MacBook Air M1, CPU only | median ≤ 0.5 s, p95 ≤ 1.0 s | median ≤ 0.3 s |
| O4 | Top-1 over 120 controlled webcam trials, 21-sign demo vocabulary, frozen demo model | ≥ 75% | ≥ 85% |
| O5 | Robustness analysis + mitigation | analysis + ≥ 1 mitigation evaluated | mirrored-input gap ≤ 3 pp, only if mirroring is shown to be semantically safe (PRE-06) |

Notes
- O3 was measured on 2026-12-14 before this file was written (D-15), so it is not a held-out result; the webcam
  sessions (O4) re-measure it on the real camera.
- The O5 internal target does not apply: mirroring stays off because no per-sign semantic-safety check was done (PRE-06).
