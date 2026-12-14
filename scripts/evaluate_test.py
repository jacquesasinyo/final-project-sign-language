"""One-time AUTSL test-split evaluation of frozen runs (O1, O2, EVAL-02/03/08/09/11).

Run this ONCE per frozen configuration, after the design freeze (D-18). It refuses to evaluate a run whose
test result already exists, so the test split cannot be used for selection by accident.

    python scripts/evaluate_test.py --name benchmark --run outputs/runs/<m0 s0> ... outputs/runs/<m1 s2>
    python scripts/evaluate_test.py --name demo --run outputs/runs_demo/<frozen demo run>

Per run: outputs/test/<run>.json with accuracy, macro-F1, per-class P/R/F1, confusion matrix, per-signer accuracy,
most-confused pairs, and the missing-hand rate of correct vs wrong clips (EVAL-09).
Summary: outputs/test/summary_<name>.json with mean ± std per model type over seeds (EVAL-08), parameters and
training time.
"""
import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from tsl.augment import L_FLAG, R_FLAG
from tsl.data import load_split, signer_of
from tsl.evaluate import compute_metrics, most_confused
from tsl.realtime import load_run
from tsl.train import git_commit

OUT = Path("outputs/test")


def evaluate(run):
    meta = json.loads((run / "config.json").read_text())
    model, labels, _ = load_run(run)
    X, y, ids, skipped = load_split(meta["config"], "test", meta["class_ids"])
    pred = model.predict(X, verbose=0, batch_size=256).argmax(1)
    m = compute_metrics(y, pred, labels)
    signers = np.array([signer_of(s) for s in ids])
    m["per_signer_accuracy"] = {int(s): float((pred[signers == s] == y[signers == s]).mean())
                                for s in sorted(set(signers))}
    m["most_confused"] = most_confused(m["confusion_matrix"], labels, k=10)
    no_hand = ((X[..., L_FLAG] == 0) & (X[..., R_FLAG] == 0)).mean(axis=1)  # fraction of frames with no hand
    ok = pred == y
    m["missing_hands"] = dict(
        frames_without_hand_correct=float(no_hand[ok].mean()) if ok.any() else None,
        frames_without_hand_wrong=float(no_hand[~ok].mean()) if (~ok).any() else None,
        wrong_clips=[dict(sample_id=ids[i], true=labels[y[i]], predicted=labels[pred[i]],
                          frames_without_hand=round(float(no_hand[i]), 3)) for i in np.flatnonzero(~ok)])
    val = json.loads((run / "val_metrics.json").read_text())
    m.update(run=run.name, model=meta["model"], seed=meta["seed"], params=val["params"],
             train_seconds=val["train_seconds"], val_macro_f1=val["macro_f1"], skipped=skipped,
             augmentation=meta.get("augmentation", dict(hand_dropout=0.0)),
             timestamp=datetime.now().strftime("%Y%m%d-%H%M%S"), git_commit=git_commit())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="summary name, e.g. benchmark or demo")
    ap.add_argument("--run", nargs="+", required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [Path(r) for r in args.run]
    done = [r.name for r in runs if (OUT / f"{r.name}.json").exists()]
    if done:
        raise SystemExit(f"Test results already exist for {done}: the test split is evaluated once (EVAL-03).")

    by_model = defaultdict(list)
    for run in runs:
        m = evaluate(run)
        (OUT / f"{run.name}.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))
        by_model[m["model"]].append(m)
        print(f"{run.name}: test acc {m['accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f} (n={m['n']}); "
              f"no-hand frames correct {m['missing_hands']['frames_without_hand_correct']:.3f} vs wrong "
              f"{m['missing_hands']['frames_without_hand_wrong'] if m['missing_hands']['frames_without_hand_wrong'] is not None else float('nan'):.3f}")

    summary = dict(name=args.name, timestamp=datetime.now().strftime("%Y%m%d-%H%M%S"), git_commit=git_commit(),
                   models={})
    for model, ms in by_model.items():
        acc, f1 = np.array([m["accuracy"] for m in ms]), np.array([m["macro_f1"] for m in ms])
        summary["models"][model] = dict(
            runs=[m["run"] for m in ms], seeds=[m["seed"] for m in ms], n_test=ms[0]["n"], params=ms[0]["params"],
            accuracy_mean=float(acc.mean()), accuracy_std=float(acc.std(ddof=1)) if len(ms) > 1 else 0.0,
            macro_f1_mean=float(f1.mean()), macro_f1_std=float(f1.std(ddof=1)) if len(ms) > 1 else 0.0,
            macro_f1_per_seed=f1.tolist(), train_seconds_mean=float(np.mean([m["train_seconds"] for m in ms])),
            val_macro_f1_mean=float(np.mean([m["val_macro_f1"] for m in ms])))
        s = summary["models"][model]
        print(f"{model.upper()}: test macro-F1 {s['macro_f1_mean']:.4f} ± {s['macro_f1_std']:.4f}, accuracy "
              f"{s['accuracy_mean']:.4f} ± {s['accuracy_std']:.4f} over seeds {s['seeds']}; {s['params']:,} params")
    (OUT / f"summary_{args.name}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {OUT}/summary_{args.name}.json")


if __name__ == "__main__":
    main()
