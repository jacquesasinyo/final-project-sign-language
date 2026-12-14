"""Synthetic robustness tests (ROB-01, O5) for one or more trained runs.

Perturbs the cached feature sequences of a split with `tsl.augment` and reports accuracy and macro-F1:
  - missing hands: each hand of each frame dropped with probability p (what a missed MediaPipe detection gives),
  - coordinate noise: Gaussian, std in shoulder widths, on detected points,
  - mirroring: x negated and left/right swapped (opposite dominant hand); measurement only (PRE-06).
Random settings are repeated with 3 seeds (mean and std reported). Development uses the validation split;
the test split is run once at the end, after the freeze (ROB-01, EVAL-03).

    python scripts/robustness.py --run outputs/runs/<run> [more runs]
Results: outputs/robustness/<run name>_<split>.json
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from tsl.augment import coord_noise, hand_dropout, mirror
from tsl.data import load_split
from tsl.evaluate import compute_metrics
from tsl.realtime import load_run
from tsl.train import git_commit

DROPOUT = [0.0, 0.1, 0.2, 0.3, 0.5]
NOISE = [0.01, 0.02, 0.05]
REPEATS = [0, 1, 2]


def score(model, X, y, labels):
    m = compute_metrics(y, model.predict(X, verbose=0, batch_size=256).argmax(1), labels)
    return m["accuracy"], m["macro_f1"]


def repeated(model, X, y, labels, perturb):
    accs, f1s = zip(*(score(model, perturb(X, np.random.default_rng(s)), y, labels) for s in REPEATS))
    return dict(accuracy=float(np.mean(accs)), accuracy_std=float(np.std(accs)),
                macro_f1=float(np.mean(f1s)), macro_f1_std=float(np.std(f1s)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="test only once, after the design freeze (EVAL-03)")
    args = ap.parse_args()
    out_dir = Path("outputs/robustness")
    out_dir.mkdir(parents=True, exist_ok=True)

    for run in args.run:
        run = Path(run)
        meta = json.loads((run / "config.json").read_text())
        model, labels, _ = load_run(run)
        X, y, _, skipped = load_split(meta["config"], args.split, meta["class_ids"])
        res = dict(run=run.name, split=args.split, n=int(len(y)), skipped=len(skipped), git_commit=git_commit(),
                   timestamp=datetime.now().strftime("%Y%m%d-%H%M%S"), repeats=len(REPEATS),
                   augmentation=meta.get("augmentation", dict(hand_dropout=0.0)))
        acc, f1 = score(model, X, y, labels)
        res["clean"] = dict(accuracy=acc, macro_f1=f1)
        res["hand_dropout"] = {str(p): repeated(model, X, y, labels, lambda Z, r, p=p: hand_dropout(Z, p, r))
                               for p in DROPOUT}
        res["coord_noise"] = {str(s): repeated(model, X, y, labels, lambda Z, r, s=s: coord_noise(Z, s, r))
                              for s in NOISE}
        acc, f1 = score(model, mirror(X), y, labels)
        res["mirror"] = dict(accuracy=acc, macro_f1=f1)
        path = out_dir / f"{run.name}_{args.split}.json"
        path.write_text(json.dumps(res, indent=2))

        print(f"\n{run.name} ({args.split}, n={res['n']}): clean acc {res['clean']['accuracy']:.4f} "
              f"F1 {res['clean']['macro_f1']:.4f}")
        for p, r in res["hand_dropout"].items():
            print(f"  hand dropout {float(p):.0%}: acc {r['accuracy']:.4f} ± {r['accuracy_std']:.4f}  "
                  f"F1 {r['macro_f1']:.4f}")
        for s, r in res["coord_noise"].items():
            print(f"  noise {s}: acc {r['accuracy']:.4f} ± {r['accuracy_std']:.4f}  F1 {r['macro_f1']:.4f}")
        print(f"  mirrored: acc {res['mirror']['accuracy']:.4f}  F1 {res['mirror']['macro_f1']:.4f}")
        print(f"  -> {path}")


if __name__ == "__main__":
    main()
