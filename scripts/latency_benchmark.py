"""O3 / EVAL-07 latency benchmark on the reference machine (CPU only), using AUTSL validation clips.

Each clip is replayed frame by frame through the same streaming path as the live demo
(`FrameExtractor.process` during "recording", then `finish` + `predict_raw` after "stop"), so it reports:
  - MediaPipe time per frame (ms),
  - model forward time per window (ms, repeated calls on one feature window): via `model.predict` (what the
    live path uses, includes Keras' fixed per-call overhead) and via a compiled `tf.function` call (the network itself),
  - post-stop delay: from the last frame to the prediction (s) = what the user waits after pressing Space.
The camera itself is not involved; the real webcam delay is logged per trial by `tsl.realtime --eval`
(trials.csv, latency_s) and reported by scripts/live_report.py.

    python scripts/latency_benchmark.py --run outputs/runs_demo/<m0 run> outputs/runs_demo/<m1 run>
Results: outputs/latency/<timestamp>/latency.json and per_clip.csv
"""
import argparse
import csv
import json
import platform
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from tsl.features import clip_features
from tsl.landmarks import FrameExtractor, read_video
from tsl.realtime import load_run, predict_raw
from tsl.train import git_commit
from tsl.utils import load_config


def stats(xs):
    xs = np.asarray(xs, dtype=float)
    return dict(n=int(xs.size), median=float(np.median(xs)), p95=float(np.percentile(xs, 95)),
                mean=float(xs.mean()), max=float(xs.max()))


def machine():
    def sysctl(key):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    return dict(model=sysctl("hw.model"), cpu=sysctl("machdep.cpu.brand_string") or platform.processor(),
                ram_gb=round(int(sysctl("hw.memsize") or 0) / 2**30, 1), python=platform.python_version())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--run", nargs="+", required=True, help="one or more run directories (model.keras)")
    ap.add_argument("--n-clips", type=int, default=30, help="validation clips per model")
    ap.add_argument("--warmup", type=int, default=3, help="clips run first and not counted")
    ap.add_argument("--forward-reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    cfg = load_config(args.config)
    with open(cfg["manifest_path"], newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val" and r["extraction_status"] == "ok"]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.warmup + args.n_clips]
    root = Path(cfg["data_root"])
    videos = {r["sample_id"]: read_video(root / r["video_path"]) for r in rows}  # decode up front: not timed

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path("outputs/latency") / stamp
    out.mkdir(parents=True)
    per_clip, summary = [], dict(timestamp=stamp, machine=machine(), gpu_visible=[g.name for g in gpus],
                                 git_commit=git_commit(), config=args.config, seed=args.seed,
                                 n_clips=args.n_clips, warmup=args.warmup, models={})

    for run in args.run:
        model, labels, seq_len = load_run(run)
        frame_ms, post_stop_s = [], []
        for k, r in enumerate(rows):
            ext = FrameExtractor()
            for frame in videos[r["sample_id"]]:
                ext.process(frame)                       # during recording (streamed)
            t0 = time.perf_counter()                     # "stop" pressed after the last frame
            raw = ext.finish()
            probs, feats = predict_raw(raw, model, seq_len)
            dt = time.perf_counter() - t0
            if k < args.warmup:
                continue
            frame_ms += ext.frame_ms
            post_stop_s.append(dt)
            per_clip.append(dict(run=Path(run).name, sample_id=r["sample_id"], label=r["label"],
                                 predicted=labels[int(probs.argmax())], n_frames=len(ext.frame_ms),
                                 mediapipe_ms_median=round(float(np.median(ext.frame_ms)), 2),
                                 post_stop_s=round(dt, 4)))
        x = feats[None]
        for _ in range(10):
            model.predict(x, verbose=0)
        fwd = []
        for _ in range(args.forward_reps):
            t0 = time.perf_counter()
            model.predict(x, verbose=0)
            fwd.append((time.perf_counter() - t0) * 1000)
        xt = tf.constant(x)
        graph_fn = tf.function(lambda t: model(t, training=False))  # compiled graph, no predict() overhead
        for _ in range(10):
            graph_fn(xt)
        call = []
        for _ in range(args.forward_reps):
            t0 = time.perf_counter()
            graph_fn(xt).numpy()
            call.append((time.perf_counter() - t0) * 1000)
        summary["models"][Path(run).name] = dict(
            params=int(model.count_params()), mediapipe_ms_per_frame=stats(frame_ms),
            forward_ms_per_window=stats(fwd), forward_call_ms_per_window=stats(call), post_stop_delay_s=stats(post_stop_s))
        s = summary["models"][Path(run).name]
        print(f"{Path(run).name}: params {s['params']:,} | MediaPipe/frame median "
              f"{s['mediapipe_ms_per_frame']['median']:.1f} ms (p95 {s['mediapipe_ms_per_frame']['p95']:.1f}) | "
              f"forward predict() median {s['forward_ms_per_window']['median']:.1f} ms, compiled call "
              f"{s['forward_call_ms_per_window']['median']:.1f} ms | post-stop median "
              f"{s['post_stop_delay_s']['median']:.3f} s (p95 {s['post_stop_delay_s']['p95']:.3f})")

    (out / "latency.json").write_text(json.dumps(summary, indent=2))
    with open(out / "per_clip.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_clip[0]))
        w.writeheader()
        w.writerows(per_clip)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
