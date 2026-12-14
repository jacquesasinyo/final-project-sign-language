"""Localhost studio server & browser launcher for TİD recognition (Phase 2).

Exposes the shared Python pipeline (`tsl.landmarks.FrameExtractor`, `tsl.features`,
`tsl.diagnostics.analyze_clip`, `tsl.evaluate.live_summary`) over localhost HTTP + WebSocket
and opens `http://127.0.0.1:8420` in a regular browser tab.

Runs on FastAPI + Uvicorn when installed (full WebSocket + REST + MJPEG), and falls back
automatically to Python's built-in `ThreadingHTTPServer` if FastAPI/Uvicorn are absent.
If no trained `.keras` run or MediaPipe venv is active yet, an explicitly badged
`SANDBOX DEMO` engine allows end-to-end UI, camera, and chart testing without ever
fabricating saved experiment metrics (CLAUDE.md).

Usage:
    python -m tsl.server [--port 8420] [--config configs/demo.yaml] [--run <dir>] [--no-browser]
"""
import argparse
import base64
import csv
import importlib.util
import json
import mimetypes
import os
import random
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import yaml

from tsl.diagnostics import analyze_clip
from tsl.evaluate import live_summary
from tsl.features import N_FEATURES, ClipFailed, clip_features
from tsl.landmarks import FrameExtractor, read_video
from tsl.realtime import eval_plan
from tsl.utils import load_classes, load_config

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

REPO_ROOT = Path(__file__).resolve().parents[2]
TRIAL_FIELDS = [
    "trial", "target", "predicted", "correct", "confidence", "top3",
    "status", "latency_s", "duration_s", "n_frames", "timestamp",
]


def _has_module(name):
    return importlib.util.find_spec(name) is not None


def _git_commit(repo_root=REPO_ROOT):
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(["git", "status", "--porcelain"], cwd=repo_root, capture_output=True, text=True).stdout.strip()
        )
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "no-commit"


class _SandboxAttentionLayer:
    """Deterministic motion-energy temporal attention layer used only in explicitly badged SANDBOX mode."""

    def weights_over_time(self, x):
        # Weight frames by normalised hand-coordinate motion magnitude so idle start/end frames get low weight
        arr = np.asarray(x, dtype=np.float32)  # (B, T, 100)
        hands = arr[:, :, :84]
        vel = np.zeros((arr.shape[0], arr.shape[1]), dtype=np.float32)
        vel[:, 1:] = np.linalg.norm(hands[:, 1:] - hands[:, :-1], axis=2)
        scores = 2.8 * vel + 0.35 * (arr[:, :, -2] + arr[:, :, -1])
        scores = scores - scores.max(axis=1, keepdims=True)
        w = np.exp(scores)
        return w / np.maximum(w.sum(axis=1, keepdims=True), 1e-8)


class SandboxM1Model:
    """Lightweight NumPy stub of M1 (BiGRU + AttentionPool) for UI testing when `.keras` runs are absent."""

    def __init__(self, n_classes, seed=2026):
        rng = np.random.default_rng(seed)
        self.n_classes = n_classes
        self._att = _SandboxAttentionLayer()
        self.layers = [lambda x, training=False: x, self._att]
        self._proj = rng.normal(0.0, 0.35, size=(N_FEATURES, n_classes)).astype(np.float32)
        # Distinct class prototypes across hand spatial quadrants so synthetic signs separate cleanly over time
        angles = np.linspace(0, 2 * np.pi, n_classes, endpoint=False)
        for c, ang in enumerate(angles):
            self._proj[0:42:2, c] += 0.45 * np.cos(ang)
            self._proj[1:42:2, c] += 0.45 * np.sin(ang)
            self._proj[42:84:2, c] -= 0.35 * np.sin(ang)
            self._proj[43:84:2, c] += 0.35 * np.cos(ang)

    def predict(self, batch, verbose=0):
        arr = np.asarray(batch, dtype=np.float32)  # (B, T, 100)
        w = self._att.weights_over_time(arr)[:, :, None]  # (B, T, 1)
        pooled = (arr * w).sum(axis=1)  # (B, 100)
        # Activity scale keeps rest-pose prefixes near uniform uncertainty and sharpens mid-gesture
        motion = np.linalg.norm(np.diff(arr[:, :, :84], axis=1), axis=2).mean(axis=1, keepdims=True)
        gain = np.clip(motion * 9.0, 0.25, 3.4)
        logits = (pooled @ self._proj) * gain
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


_TRANSCODE_LOCK = threading.Lock()


def browser_playable(video, cache_dir):
    """AUTSL clips are MPEG-4 Part 2 (fourcc FMP4), which browsers cannot play in <video>. Re-encode once to
    H.264 with OpenCV (no extra dependency) and cache the copy; fall back to the original file on failure."""
    if cv2 is None:
        return Path(video)
    out = Path(cache_dir) / f"{Path(video).stem}.mp4"
    with _TRANSCODE_LOCK:
        if out.exists():
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.mp4")
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"avc1"), fps, size)
        n = 0
        if writer.isOpened():
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(frame)
                n += 1
        writer.release()
        cap.release()
        if n == 0 or not tmp.exists() or tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
            return Path(video)  # H.264 encoder unavailable on this machine: serve the original
        tmp.replace(out)
        return out


def generate_sandbox_raw_clip(duration_s, class_index, n_classes, fps=30, seed=None):
    """Synthesize a realistic 2-hand + upper-body `(F, ...)` landmark clip for SANDBOX UI testing."""
    F = max(12, int(round(duration_s * fps)))
    rng = np.random.default_rng(seed)
    ang = 2 * np.pi * (class_index % max(n_classes, 1)) / max(n_classes, 1)

    pose = np.full((F, 33, 4), np.nan, dtype=np.float32)
    for idx, pt in [
        (0, (0.50, 0.22)),   # nose
        (11, (0.60, 0.42)),  # left shoulder
        (12, (0.40, 0.42)),  # right shoulder
        (13, (0.64, 0.62)),  # left elbow
        (14, (0.36, 0.62)),  # right elbow
    ]:
        pose[:, idx, :2] = pt
        pose[:, idx, 2:] = [0.0, 0.99]

    left_hand = np.full((F, 21, 3), np.nan, dtype=np.float32)
    right_hand = np.full((F, 21, 3), np.nan, dtype=np.float32)
    two_handed = (class_index % 4) != 3

    lead = max(2, int(0.16 * F))
    trail = max(2, int(0.16 * F))
    active_end = max(lead + 3, F - trail)

    finger_offsets = np.stack([
        np.linspace(0.0, 0.055, 21, dtype=np.float32) * np.cos(np.arange(21) * 0.5),
        np.linspace(0.0, -0.065, 21, dtype=np.float32),
        np.zeros(21, dtype=np.float32),
    ], axis=1)

    for f in range(F):
        if lead <= f < active_end:
            phase = (f - lead) / max(active_end - lead - 1, 1)
            env = float(np.sin(np.pi * phase))
            lx = 0.56 + 0.14 * env * float(np.cos(ang)) + 0.02 * float(np.sin(4 * np.pi * phase))
            ly = 0.46 - 0.14 * env + 0.10 * env * float(np.sin(ang))
            rx = 0.44 - 0.12 * env * float(np.sin(ang))
            ry = (0.47 - 0.13 * env + 0.09 * env * float(np.cos(ang))) if two_handed else 0.74
        else:
            lx, ly = 0.63, 0.74  # rest pose: wrist below elbow (D-07 idle)
            rx, ry = 0.37, 0.74

        jitter = rng.normal(0.0, 0.0018, size=(21, 3)).astype(np.float32)
        pose[f, 15, :2] = [lx, ly]
        pose[f, 15, 2:] = [0.0, 0.98]
        pose[f, 16, :2] = [rx, ry]
        pose[f, 16, 2:] = [0.0, 0.98]

        # Simulate a brief 2-frame motion-blur hand drop mid-clip for O5 tracking strip visualization
        drop_l = (f in (F // 2, F // 2 + 1)) and F > 24
        if not drop_l:
            left_hand[f] = np.array([lx, ly, 0.0], dtype=np.float32) + finger_offsets + jitter
        if two_handed or lead <= f < active_end:
            if two_handed:
                right_hand[f] = np.array([rx, ry, 0.0], dtype=np.float32) - finger_offsets * [1, -1, 1] + jitter

    return dict(
        left_hand=left_hand,
        right_hand=right_hand,
        pose=pose,
        image_size=np.array([640, 480], dtype=np.int32),
    )


class StudioEngine:
    """Thread-safe backend controller for live capture, model runs, reference signs, and O4 eval logging."""

    def __init__(self, repo_root=REPO_ROOT, config_path="configs/demo.yaml", initial_run=None, camera_index=None):
        self.repo_root = Path(repo_root).resolve()
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._state_seq = 0

        self.capabilities = {
            "opencv": cv2 is not None,
            "mediapipe": _has_module("mediapipe"),
            "keras": _has_module("keras"),
            "fastapi": _has_module("fastapi") and _has_module("uvicorn"),
        }

        cfg_rel = config_path if Path(config_path).exists() else "configs/default.yaml"
        self.config_path = cfg_rel
        self.cfg = self._load_repo_config(cfg_rel)
        if camera_index is not None:
            self.cfg["demo"]["camera_index"] = int(camera_index)

        self.camera_source = "opencv" if (self.capabilities["opencv"] and self.capabilities["mediapipe"]) else "browser"
        self.flip_input = bool(self.cfg["demo"]["flip_input"])
        self.min_seconds = float(self.cfg["demo"]["min_seconds"])
        self.max_seconds = float(self.cfg["demo"]["max_seconds"])
        self.confidence_threshold = float(self.cfg["demo"]["confidence_threshold"])
        self.camera_index = int(self.cfg["demo"]["camera_index"])

        self.classes, self.demo_phrase = self._read_vocab(self.cfg["classes_file"])
        self.label_names = [c["tr"] for c in sorted(self.classes, key=lambda x: x["id"])]
        self.seq_len = int(self.cfg["seq_len"])

        # Active model state
        self.available_runs = []
        self.active_run_meta = None
        self.model = None
        self.mode = "sandbox"
        self.refresh_runs(preferred_run=initial_run)

        # Recording & camera worker state
        self._recording = False
        self._t_start = 0.0
        self._extractor = None
        self._sandbox_target_hint = None
        self._sandbox_counter = 0
        self._live_tracking = {
            "left_present": False,
            "right_present": False,
            "shoulders_present": False,
            "last_mediapipe_ms": 0.0,
            "n_frames": 0,
        }
        self.last_result = None

        self._cam_thread = None
        self._cam_stop = threading.Event()
        self._cam_streaming = False
        self._cam_fps = 0.0
        self._latest_jpeg = None

        # Active O4 live evaluation session
        self._eval = None

    def _load_repo_config(self, rel_or_abs):
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = self.repo_root / p
        with open(p, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if "base" in cfg:
            merged = self._load_repo_config(cfg.pop("base"))
            merged.update(cfg)
            return merged
        return cfg

    def _read_vocab(self, classes_rel):
        p = self.repo_root / classes_rel
        with open(p, encoding="utf-8") as f:
            raw_yaml = yaml.safe_load(f)
        classes = sorted(raw_yaml["classes"], key=lambda c: c["id"])
        return classes, raw_yaml.get("demo_phrase")

    def _autsl_available(self):
        root = self.repo_root / self.cfg["data_root"]
        manifest = self.repo_root / self.cfg["manifest_path"]
        return root.exists() and manifest.exists()

    def refresh_runs(self, preferred_run=None):
        runs = []
        for folder, vocab_tag in [("outputs/runs_demo", "demo"), ("outputs/runs", "benchmark")]:
            base = self.repo_root / folder
            if not base.exists():
                continue
            for d in sorted(base.iterdir(), reverse=True):
                if not d.is_dir() or not (d / "model.keras").exists() or not (d / "config.json").exists():
                    continue
                try:
                    meta = json.loads((d / "config.json").read_text(encoding="utf-8"))
                    val_m = (
                        json.loads((d / "val_metrics.json").read_text(encoding="utf-8"))
                        if (d / "val_metrics.json").exists()
                        else {}
                    )
                    rel = d.relative_to(self.repo_root).as_posix()
                    runs.append({
                        "id": rel,
                        "name": f"{meta.get('model', 'model').upper()} ({vocab_tag}) — {d.name}",
                        "path": str(d),
                        "model_type": meta.get("model", "m0"),
                        "vocab": vocab_tag,
                        "vocab_size": len(meta.get("label_names", [])),
                        "params": val_m.get("params"),
                        "val_macro_f1": val_m.get("macro_f1"),
                        "is_trained": True,
                    })
                except Exception:
                    continue

        runs.append({
            "id": "sandbox_m1",
            "name": "SANDBOX M1 (Untrained Demo / UI Diagnostics)",
            "path": None,
            "model_type": "m1",
            "vocab": "demo" if "demo" in self.config_path else "benchmark",
            "vocab_size": len(self.label_names),
            "params": 66582 if len(self.label_names) == 21 else 66453,
            "val_macro_f1": None,
            "is_trained": False,
        })

        with self._lock:
            self.available_runs = runs
            target_id = None
            if preferred_run:
                cand = Path(preferred_run)
                rel = cand.relative_to(self.repo_root).as_posix() if cand.is_absolute() and cand.is_relative_to(self.repo_root) else str(preferred_run)
                if any(r["id"] == rel for r in runs):
                    target_id = rel
            if target_id is None:
                trained = [r for r in runs if r["is_trained"] and self.capabilities["keras"]]
                # Prefer M1 demo run if present, otherwise newest trained run, otherwise sandbox_m1
                m1_demo = next((r for r in trained if r["model_type"] == "m1" and r["vocab"] == "demo"), None)
                target_id = (m1_demo or (trained[0] if trained else runs[-1]))["id"]
            self.select_run(target_id)

    def select_run(self, run_id):
        with self._lock:
            entry = next((r for r in self.available_runs if r["id"] == run_id), None)
            if entry is None:
                raise ValueError(f"Unknown run {run_id!r}")

            if entry["is_trained"]:
                if not self.capabilities["keras"]:
                    raise RuntimeError("TensorFlow/Keras is not installed in this Python interpreter")
                import keras
                import tsl.models  # noqa: F401
                run_dir = Path(entry["path"])
                meta = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
                self.model = keras.models.load_model(run_dir / "model.keras")
                self.label_names = list(meta["label_names"])
                self.seq_len = int(meta["config"]["seq_len"])
                cfg_file = "configs/demo.yaml" if entry["vocab"] == "demo" else "configs/default.yaml"
                if (self.repo_root / cfg_file).exists():
                    self.config_path = cfg_file
                    self.cfg = self._load_repo_config(cfg_file)
                    self.classes, self.demo_phrase = self._read_vocab(self.cfg["classes_file"])
                self.mode = "live" if self.capabilities["mediapipe"] else "offline_replay"
            else:
                self.classes, self.demo_phrase = self._read_vocab(self.cfg["classes_file"])
                self.label_names = [c["tr"] for c in sorted(self.classes, key=lambda x: x["id"])]
                self.seq_len = int(self.cfg["seq_len"])
                self.model = SandboxM1Model(len(self.label_names))
                self.mode = "sandbox"

            self.active_run_meta = dict(entry, vocab_size=len(self.label_names))
            self._bump_locked()

    def set_vocabulary(self, vocab_name):
        cfg_file = "configs/demo.yaml" if vocab_name == "demo" else "configs/default.yaml"
        if not (self.repo_root / cfg_file).exists():
            raise ValueError(f"Missing config {cfg_file}")
        with self._lock:
            if self._recording:
                raise RuntimeError("Cannot switch vocabulary during active recording")
            self.config_path = cfg_file
            self.cfg = self._load_repo_config(cfg_file)
            self.classes, self.demo_phrase = self._read_vocab(self.cfg["classes_file"])
            self.label_names = [c["tr"] for c in sorted(self.classes, key=lambda x: x["id"])]
            self.seq_len = int(self.cfg["seq_len"])
            self.refresh_runs()

    def update_settings(self, payload):
        restart_cam = False
        with self._lock:
            if "vocab" in payload and payload["vocab"] in ("demo", "benchmark"):
                cur_vocab = "demo" if "demo" in self.config_path else "benchmark"
                if payload["vocab"] != cur_vocab:
                    self.set_vocabulary(payload["vocab"])
            if "run_id" in payload and payload["run_id"] != (self.active_run_meta or {}).get("id"):
                self.select_run(payload["run_id"])
            if "flip_input" in payload:
                self.flip_input = bool(payload["flip_input"])
            if "min_seconds" in payload:
                self.min_seconds = max(0.5, float(payload["min_seconds"]))
            if "max_seconds" in payload:
                self.max_seconds = max(self.min_seconds + 0.3, float(payload["max_seconds"]))
            if "confidence_threshold" in payload:
                self.confidence_threshold = float(np.clip(float(payload["confidence_threshold"]), 0.0, 1.0))
            if "camera_index" in payload and int(payload["camera_index"]) != self.camera_index:
                self.camera_index = int(payload["camera_index"])
                restart_cam = self._cam_streaming
            if "camera_source" in payload and payload["camera_source"] in ("opencv", "browser"):
                if payload["camera_source"] == "opencv" and not self.capabilities["opencv"]:
                    raise RuntimeError("OpenCV is not installed; using browser camera preview")
                self.camera_source = payload["camera_source"]
                restart_cam = True
            self._bump_locked()

        if restart_cam:
            self.stop_camera()
            if self.camera_source == "opencv":
                self.start_camera()
        return self.get_state()

    def _bump_locked(self):
        self._state_seq += 1
        self._cond.notify_all()

    def wait_for_update(self, last_seq, timeout=0.25):
        with self._cond:
            if self._state_seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._state_seq, self.get_state()

    def probe_cameras(self, max_index=4):
        if cv2 is None:
            return []
        found = []
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx)
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if ok and frame is not None:
                found.append({"index": idx, "width": int(frame.shape[1]), "height": int(frame.shape[0])})
            cap.release()
        return found

    def start_camera(self):
        if cv2 is None or self.camera_source != "opencv":
            return False
        with self._lock:
            if self._cam_thread is not None and self._cam_thread.is_alive():
                return True
            self._cam_stop.clear()
            self._cam_thread = threading.Thread(target=self._camera_loop, daemon=True, name="tsl-camera")
            self._cam_thread.start()
            return True

    def stop_camera(self):
        self._cam_stop.set()
        t = self._cam_thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        with self._lock:
            self._cam_streaming = False
            self._cam_fps = 0.0
            self._bump_locked()

    def _camera_loop(self):
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            with self._lock:
                self._cam_streaming = False
                self._bump_locked()
            return

        with self._lock:
            self._cam_streaming = True
            self._bump_locked()

        fps_t0, fps_n = time.monotonic(), 0
        try:
            while not self._cam_stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue
                fps_n += 1
                now = time.monotonic()
                if now - fps_t0 >= 1.0:
                    with self._lock:
                        self._cam_fps = round(fps_n / (now - fps_t0), 1)
                    fps_t0, fps_n = now, 0

                view = cv2.flip(frame, 1)
                ok_jpg, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_jpg:
                    with self._lock:
                        self._latest_jpeg = buf.tobytes()

                auto_stop = False
                with self._lock:
                    if self._recording and self._extractor is not None:
                        inp = view if self.flip_input else frame
                        status = self._extractor.process(inp)
                        self._live_tracking = {
                            "left_present": status["left_present"],
                            "right_present": status["right_present"],
                            "shoulders_present": status["shoulders_present"],
                            "last_mediapipe_ms": status["mediapipe_ms"],
                            "n_frames": status["n_frames"],
                        }
                        if time.monotonic() - self._t_start >= self.max_seconds:
                            auto_stop = True
                        self._bump_locked()
                if auto_stop:
                    self.stop_recording()
        finally:
            cap.release()
            with self._lock:
                self._cam_streaming = False
                self._bump_locked()

    def latest_jpeg_frame(self):
        with self._lock:
            return self._latest_jpeg

    def start_recording(self, target_hint=None):
        if self.camera_source == "opencv":
            self.start_camera()
        with self._lock:
            if self._recording:
                return self.get_state()
            if self._extractor is not None:
                self._extractor.close()
                self._extractor = None
            if self.capabilities["mediapipe"] and self.mode != "sandbox":
                self._extractor = FrameExtractor()
            self._sandbox_target_hint = target_hint
            self._t_start = time.monotonic()
            self._recording = True
            self._live_tracking = {
                "left_present": self.mode == "sandbox",
                "right_present": self.mode == "sandbox",
                "shoulders_present": self.mode == "sandbox",
                "last_mediapipe_ms": 11.4 if self.mode == "sandbox" else 0.0,
                "n_frames": 0,
            }
            self._bump_locked()
            return self.get_state()

    def push_browser_frames(self, frames_b64):
        """Process base64 JPEG frames captured from a browser `<video>` canvas when MediaPipe is active."""
        if cv2 is None:
            return {"processed": 0}
        decoded = []
        for item in frames_b64:
            raw_b64 = item.split(",", 1)[-1]
            arr = np.frombuffer(base64.b64decode(raw_b64), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                decoded.append(img)
        with self._lock:
            if not self._recording or self._extractor is None:
                return {"processed": 0}
            status = None
            for frame in decoded:
                inp = cv2.flip(frame, 1) if self.flip_input else frame
                status = self._extractor.process(inp)
            if status:
                self._live_tracking = {
                    "left_present": status["left_present"],
                    "right_present": status["right_present"],
                    "shoulders_present": status["shoulders_present"],
                    "last_mediapipe_ms": status["mediapipe_ms"],
                    "n_frames": status["n_frames"],
                }
                self._bump_locked()
            return {"processed": len(decoded)}

    def cancel_recording(self):
        with self._lock:
            self._recording = False
            if self._extractor is not None:
                self._extractor.close()
                self._extractor = None
            self._bump_locked()
            return self.get_state()

    def stop_recording(self, simulated_duration_s=None):
        with self._lock:
            if not self._recording:
                return self.last_result
            self._recording = False
            t_stop_mono = time.monotonic()
            t_stop_perf = time.perf_counter()
            dur = float(simulated_duration_s) if simulated_duration_s is not None else (t_stop_mono - self._t_start)
            dur = min(dur, self.max_seconds + 0.05)
            ext, self._extractor = self._extractor, None
            model = self.model
            labels = list(self.label_names)
            seq_len = self.seq_len
            mode = self.mode
            hint = self._sandbox_target_hint
            if hint is None and self._eval is not None and self._eval["index"] < len(self._eval["plan"]):
                hint = self._eval["plan"][self._eval["index"]]
            self._sandbox_counter += 1
            counter = self._sandbox_counter

        stamp_iso = datetime.now().isoformat(timespec="seconds")

        if dur < self.min_seconds:
            if ext is not None:
                n_fr = len(ext.left)
                ext.close()
            else:
                n_fr = int(round(dur * 30))
            res = {
                "status": "too_short",
                "message": f"Too short ({dur:.2f}s < {self.min_seconds:.1f}s minimum) — record a full gesture",
                "duration_s": round(dur, 3),
                "n_frames": n_fr,
                "timestamp": stamp_iso,
                "mode": mode,
            }
            with self._lock:
                self._record_eval_attempt_locked(res, raw=None, t_stop_perf=t_stop_perf)
                self.last_result = res
                self._bump_locked()
            return res

        try:
            if ext is not None:
                frame_ms = list(ext.frame_ms)
                raw = ext.finish()
            else:
                # SANDBOX mode: synthesize raw landmarks and run the real tsl.features + tsl.diagnostics pipeline
                cls_idx = labels.index(hint) if (hint in labels) else (counter % len(labels))
                raw = generate_sandbox_raw_clip(dur, cls_idx, len(labels), seed=2026 + counter)
                frame_ms = [11.2 + (i % 4) * 0.6 for i in range(len(raw["left_hand"]))]

            bundle = analyze_clip(
                raw,
                model,
                labels,
                seq_len=seq_len,
                duration_s=dur,
                frame_ms=frame_ms,
                t_stop_perf=t_stop_perf,
            )
            below_thresh = bundle["confidence"] < self.confidence_threshold
            bundle.update(
                status="uncertain" if below_thresh else "ok",
                message=(
                    f"Uncertain ({bundle['confidence']:.2f} < {self.confidence_threshold:.2f})"
                    if below_thresh
                    else f"{bundle['predicted']} ({bundle['confidence'] * 100:.1f}%)"
                ),
                duration_s=round(dur, 3),
                n_frames=int(len(raw["left_hand"])),
                timestamp=stamp_iso,
                mode=mode,
                is_trained=bool(self.active_run_meta and self.active_run_meta["is_trained"]),
            )
        except (ValueError, ClipFailed) as e:
            err_msg = str(e)
            raw = None
            bundle = {
                "status": "no_hand" if "no hand" in err_msg else "failed",
                "message": f"No prediction: {err_msg}",
                "duration_s": round(dur, 3),
                "n_frames": 0,
                "timestamp": stamp_iso,
                "mode": mode,
            }

        with self._lock:
            self._record_eval_attempt_locked(bundle, raw=raw, t_stop_perf=t_stop_perf)
            self.last_result = bundle
            self._bump_locked()
        return bundle

    # --- Controlled Evaluation (LIVE-01..05 / O4) ---

    def start_eval_session(self, signer, condition, reps=1, seed=0, extras=0, block=None):
        signer = str(signer or "").strip()
        condition = str(condition or "").strip()
        if not signer or not condition:
            raise ValueError("Both signer and condition are required")
        reps = max(0 if int(extras or 0) > 0 else 1, int(reps))  # reps 0 + extras = only a block's extras (D-16)
        seed = int(seed)

        with self._lock:
            if block:  # a final O4 block (D-16): only the frozen, real pipeline may be logged
                frozen = self.cfg.get("frozen_run")
                run_id = (self.active_run_meta or {}).get("id")
                problems = [msg for bad, msg in (
                    (self.mode != "live", f"mode is '{self.mode}', not 'live' (no camera/MediaPipe or no trained model)"),
                    (not frozen or Path(str(run_id)).name != Path(frozen).name,
                     f"loaded model is '{run_id}', not the frozen run '{frozen}'"),
                    (self.camera_source != "opencv", "camera source must be 'opencv' (Python camera), not the browser"),
                    (not self.flip_input, "Flip Input must be ON (D-08)"),
                ) if bad]
                if problems:
                    raise ValueError("Cannot start a final block: " + "; ".join(problems))
            labels = list(self.label_names)
            plan = eval_plan(labels, reps, int(extras or 0), int(block) if block else None, seed)  # D-16
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            rel_dir = Path("outputs/live") / f"{stamp}_{signer}_{condition}"
            session_dir = self.repo_root / rel_dir
            (session_dir / "landmarks").mkdir(parents=True, exist_ok=True)
            meta = dict(
                timestamp=stamp,
                run=str((self.active_run_meta or {}).get("id", "sandbox_m1")),
                is_trained=bool((self.active_run_meta or {}).get("is_trained", False)),
                mode=self.mode,
                signer=signer,
                condition=condition,
                reps=reps,
                seed=seed,
                extras=int(extras or 0),
                block=block,
                flip_input=self.flip_input,
                camera_index=self.camera_index,
                min_seconds=self.min_seconds,
                max_seconds=self.max_seconds,
                labels=labels,
                plan=plan,
                git_commit=_git_commit(self.repo_root),
            )
            (session_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            with open(session_dir / "trials.csv", "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=TRIAL_FIELDS).writeheader()

            self._eval = {
                "id": session_dir.name,
                "rel_dir": rel_dir.as_posix(),
                "dir": session_dir,
                "signer": signer,
                "condition": condition,
                "reps": reps,
                "seed": seed,
                "labels": labels,
                "plan": plan,
                "index": 0,
                "attempt": 0,
                "trials": [],
            }
            self._bump_locked()
            return self.get_state()["eval_session"]

    def stop_eval_session(self):
        with self._lock:
            if self._eval is None:
                return None
            summary = self._eval_snapshot_locked()
            if self._eval["trials"]:
                rep = live_summary(self._eval["trials"], self._eval["labels"])
                (self._eval["dir"] / "report.json").write_text(
                    json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            self._eval = None
            self._bump_locked()
            return summary

    def _record_eval_attempt_locked(self, bundle, raw, t_stop_perf):
        ev = self._eval
        if ev is None or ev["index"] >= len(ev["plan"]):
            return
        ev["attempt"] += 1
        trial_num = ev["index"] + 1
        target = ev["plan"][ev["index"]]
        status = bundle["status"]

        row = dict(
            trial=trial_num,
            target=target,
            predicted="",
            correct=0,
            confidence="",
            top3="",
            status="ok" if status in ("ok", "uncertain") else status,
            latency_s="",
            duration_s=bundle.get("duration_s", ""),
            n_frames=bundle.get("n_frames", 0),
            timestamp=bundle.get("timestamp", datetime.now().isoformat(timespec="seconds")),
        )

        if status == "too_short":
            row["status"] = "too_short"
        else:
            if status in ("ok", "uncertain") and raw is not None:
                np.savez_compressed(
                    ev["dir"] / "landmarks" / f"trial{trial_num:03d}_a{ev['attempt']}.npz", **raw
                )
                row["predicted"] = bundle["predicted"]
                row["correct"] = int(bundle["predicted"] == target)
                row["confidence"] = bundle["confidence"]
                row["top3"] = "|".join(f"{t['label']}:{t['prob']:.3f}" for t in bundle["top3"])
            row["latency_s"] = round(time.perf_counter() - t_stop_perf, 3)
            ev["index"] += 1
            ev["attempt"] = 0

        with open(ev["dir"] / "trials.csv", "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=TRIAL_FIELDS).writerow(row)
        ev["trials"].append(dict(row, signer=ev["signer"], condition=ev["condition"]))
        bundle["eval_trial"] = {
            "trial": trial_num,
            "target": target,
            "correct": bool(row["correct"]),
            "finished_session": ev["index"] >= len(ev["plan"]),
        }

    def _eval_snapshot_locked(self):
        ev = self._eval
        if ev is None:
            return None
        valid_trials = [t for t in ev["trials"] if t["status"] != "too_short"]
        summary = live_summary(valid_trials, ev["labels"]) if valid_trials else None
        done = ev["index"] >= len(ev["plan"])
        return {
            "id": ev["id"],
            "session_dir": ev["rel_dir"],
            "signer": ev["signer"],
            "condition": ev["condition"],
            "reps": ev["reps"],
            "seed": ev["seed"],
            "trial_index": ev["index"],
            "total_trials": len(ev["plan"]),
            "completed": done,
            "current_target": None if done else ev["plan"][ev["index"]],
            "recent_trials": ev["trials"][-10:],
            "summary": summary,
        }

    def list_eval_sessions(self):
        live_root = self.repo_root / "outputs/live"
        if not live_root.exists():
            return []
        out = []
        for s in sorted(live_root.iterdir(), reverse=True):
            if not s.is_dir() or not (s / "meta.json").exists() or not (s / "trials.csv").exists():
                continue
            try:
                meta = json.loads((s / "meta.json").read_text(encoding="utf-8"))
                with open(s / "trials.csv", newline="", encoding="utf-8") as f:
                    rows = [dict(r, signer=meta["signer"], condition=meta["condition"]) for r in csv.DictReader(f)]
                valid = [t for t in rows if t["status"] != "too_short"]
                rep = live_summary(valid, meta["labels"]) if valid else None
                out.append({
                    "id": s.name,
                    "path": s.relative_to(self.repo_root).as_posix(),
                    "timestamp": meta.get("timestamp"),
                    "signer": meta.get("signer"),
                    "condition": meta.get("condition"),
                    "run": meta.get("run"),
                    "is_trained": meta.get("is_trained", True),
                    "planned_trials": len(meta.get("plan", [])),
                    "completed_trials": len(valid),
                    "summary": rep,
                })
            except Exception:
                continue
        return out

    # --- Reference Signs (`show_sign`) & RT-04 Consistency Check ---

    def _pick_reference_clips(self, label, limit=4):
        manifest = self.repo_root / self.cfg["manifest_path"]
        data_root = self.repo_root / self.cfg["data_root"]
        if not manifest.exists() or not data_root.exists():
            return []
        with open(manifest, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == "train" and r["label"] == label]
        by_signer = {}
        for r in sorted(rows, key=lambda r: r["sample_id"]):
            by_signer.setdefault(r["signer_id"], r)
        clips = []
        for idx, signer_id in enumerate(sorted(by_signer, key=lambda s: int(s))[:limit]):
            r = by_signer[signer_id]
            vp = data_root / r["video_path"]
            if vp.exists():
                clips.append({
                    "index": idx,
                    "sample_id": r["sample_id"],
                    "signer_id": int(signer_id),
                    "duration_s": float(r.get("duration_s") or 0.0),
                    "url": f"/api/signs/{urllib.parse.quote(label)}/video/{idx}",
                    "_file": vp,
                })
        return clips

    def list_signs(self):
        with self._lock:
            phrase = self.demo_phrase or ""
            phrase_norm = phrase.lower().replace("ş", "s").replace("ç", "c").replace("ğ", "g").replace("ı", "i").replace("ö", "o").replace("ü", "u")
            classes = list(self.classes)
        items = []
        for c in classes:
            clips = self._pick_reference_clips(c["tr"])
            for cl in clips:
                cl.pop("_file", None)
            items.append({
                "id": c["id"],
                "tr": c["tr"],
                "en": c["en"],
                "in_demo_phrase": c["tr"] in phrase_norm,
                "clips": clips,
            })
        return {
            "vocab": "demo" if "demo" in self.config_path else "benchmark",
            "demo_phrase": phrase or None,
            "autsl_available": self._autsl_available(),
            "signs": items,
        }

    def resolve_sign_video(self, word, index):
        clips = self._pick_reference_clips(word, limit=max(4, index + 1))
        if 0 <= index < len(clips):
            return browser_playable(clips[index]["_file"], self.repo_root / "outputs" / "reference_h264")
        return None

    def check_video_consistency(self, rel_video_path):
        """RT-04 consistency check: run a video file through `FrameExtractor` and compare with offline cache."""
        vp = Path(rel_video_path)
        if not vp.is_absolute():
            vp = self.repo_root / vp
        if not vp.exists():
            raise FileNotFoundError(f"Video file not found: {vp}")
        frames = read_video(vp)
        with FrameExtractor() as ext:
            for fr in frames:
                ext.process(fr)
            frame_ms = list(ext.frame_ms)
            raw = ext.finish()
        with self._lock:
            model, labels, seq_len = self.model, list(self.label_names), self.seq_len
        bundle = analyze_clip(raw, model, labels, seq_len=seq_len, frame_ms=frame_ms)

        cache_path = self.repo_root / self.cfg["cache_dir"] / vp.parent.name / vp.name.replace("_color.mp4", ".npz")
        cache_cmp = None
        if cache_path.exists():
            live_feats = clip_features(raw, seq_len)
            off_feats = clip_features(dict(np.load(cache_path)), seq_len)
            cache_cmp = {
                "cache_path": cache_path.relative_to(self.repo_root).as_posix(),
                "max_abs_feature_diff": float(np.abs(live_feats - off_feats).max()),
            }
        bundle["rt04_cache_comparison"] = cache_cmp
        with self._lock:
            self.last_result = bundle
            self._bump_locked()
        return bundle

    def get_state(self):
        with self._lock:
            elapsed = round(time.monotonic() - self._t_start, 2) if self._recording else 0.0
            return {
                "seq": self._state_seq,
                "mode": self.mode,
                "capabilities": dict(self.capabilities, autsl_data=self._autsl_available()),
                "active_run": self.active_run_meta,
                "available_runs": self.available_runs,
                "vocabulary": {
                    "config": self.config_path,
                    "name": "demo" if "demo" in self.config_path else "benchmark",
                    "demo_phrase": self.demo_phrase,
                    "seq_len": self.seq_len,
                    "classes": self.classes,
                },
                "camera": {
                    "source": self.camera_source,
                    "index": self.camera_index,
                    "flip_input": self.flip_input,
                    "min_seconds": self.min_seconds,
                    "max_seconds": self.max_seconds,
                    "confidence_threshold": self.confidence_threshold,
                    "streaming": self._cam_streaming,
                    "fps": self._cam_fps,
                },
                "recording": {
                    "active": self._recording,
                    "elapsed_s": elapsed,
                    **self._live_tracking,
                },
                "last_result": self.last_result,
                "eval_session": self._eval_snapshot_locked(),
            }


_FALLBACK_SPLASH_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>TİD Recognizer — Localhost Studio</title>
  <style>
    body { margin: 0; background: #F0EFEA; color: #1C1E20; font-family: system-ui, -apple-system, sans-serif;
           display: grid; place-items: center; min-height: 100vh; }
    .card { background: #FAF9F6; border: 1px solid #DBD9D2; border-radius: 8px; padding: 28px 32px; max-width: 520px; }
    .pill { display: inline-block; background: #87CED2; color: #162426; font-size: 12px; font-weight: 600;
            padding: 3px 9px; border-radius: 6px; letter-spacing: 0.03em; }
    h1 { font-size: 20px; margin: 12px 0 8px; }
    p { color: #5C5E61; font-size: 14px; line-height: 1.5; margin: 0 0 14px; }
    code { background: #F0EFEA; border: 1px solid #DBD9D2; padding: 2px 6px; border-radius: 4px; font-size: 13px; }
  </style>
</head>
<body>
  <div class="card">
    <span class="pill">SERVER ONLINE</span>
    <h1>TİD Recognizer Localhost Backend Ready</h1>
    <p>The Python streaming &amp; diagnostics API is active. Build the frontend bundle in <code>ui/</code> (Phase 3) to load the full studio interface here, or inspect <code>/api/state</code>.</p>
  </div>
</body>
</html>
"""


def _mjpeg_generator(engine):
    engine.start_camera()
    while True:
        jpg = engine.latest_jpeg_frame()
        if jpg is not None:
            yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
        time.sleep(1.0 / 30.0)


def create_fastapi_app(engine: StudioEngine):
    """Build the FastAPI ASGI application (REST + MJPEG + WebSocket + `ui/dist` SPA host)."""
    import asyncio

    from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

    app = FastAPI(title="TİD Recognizer Studio", version="0.2.0")

    @app.get("/api/health")
    def health():
        return {"ok": True, "service": "tid-recognizer", "mode": engine.mode}

    @app.get("/api/state")
    def state():
        return engine.get_state()

    @app.get("/api/cameras")
    def cameras():
        return {"cameras": engine.probe_cameras()}

    @app.post("/api/settings")
    async def settings(req: Request):
        body = await req.json()
        try:
            return engine.update_settings(body)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/record/start")
    async def record_start(req: Request):
        body = await req.json() if req.headers.get("content-length") not in (None, "0") else {}
        return engine.start_recording(target_hint=body.get("target_hint"))

    @app.post("/api/record/frames")
    async def record_frames(req: Request):
        body = await req.json()
        return engine.push_browser_frames(body.get("frames", []))

    @app.post("/api/record/stop")
    async def record_stop(req: Request):
        body = await req.json() if req.headers.get("content-length") not in (None, "0") else {}
        return engine.stop_recording(simulated_duration_s=body.get("simulated_duration_s"))

    @app.post("/api/record/cancel")
    def record_cancel():
        return engine.cancel_recording()

    @app.get("/api/camera/stream.mjpeg")
    def camera_mjpeg():
        if not engine.capabilities["opencv"]:
            raise HTTPException(status_code=503, detail="OpenCV camera not available")
        return StreamingResponse(_mjpeg_generator(engine), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/signs")
    def signs():
        return engine.list_signs()

    @app.get("/api/signs/{word}/video/{idx}")
    def sign_video(word: str, idx: int):
        vp = engine.resolve_sign_video(word, idx)
        if vp is None:
            raise HTTPException(status_code=404, detail="Reference clip not found locally")
        return FileResponse(vp, media_type="video/mp4")

    @app.post("/api/check-video")
    async def check_video(req: Request):
        body = await req.json()
        try:
            return engine.check_video_consistency(body.get("video_path", ""))
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/eval/start")
    async def eval_start(req: Request):
        body = await req.json()
        try:
            return engine.start_eval_session(
                signer=body.get("signer"),
                condition=body.get("condition"),
                reps=body.get("reps", 1),
                seed=body.get("seed", 0),
                extras=body.get("extras", 0),
                block=body.get("block"),
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/eval/stop")
    def eval_stop():
        return {"stopped": engine.stop_eval_session()}

    @app.get("/api/eval/sessions")
    def eval_sessions():
        return {"sessions": engine.list_eval_sessions()}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        last_seq = -1
        await ws.send_json({"type": "state", "data": engine.get_state()})

        async def sender():
            nonlocal last_seq
            loop = asyncio.get_running_loop()
            while True:
                seq, snap = await loop.run_in_executor(None, engine.wait_for_update, last_seq, 0.2)
                if seq != last_seq or snap["recording"]["active"]:
                    last_seq = seq
                    await ws.send_json({"type": "state", "data": snap})

        send_task = asyncio.create_task(sender())
        try:
            while True:
                msg = await ws.receive_json()
                act = msg.get("action")
                if act == "start":
                    engine.start_recording(target_hint=msg.get("target_hint"))
                elif act == "stop":
                    engine.stop_recording()
                elif act == "cancel":
                    engine.cancel_recording()
                elif act == "toggle_flip":
                    engine.update_settings({"flip_input": not engine.flip_input})
        except WebSocketDisconnect:
            pass
        finally:
            send_task.cancel()

    ui_dist = engine.repo_root / "ui" / "dist"

    @app.get("/{full_path:path}")
    def serve_ui(full_path: str):
        if ui_dist.exists():
            candidate = (ui_dist / full_path).resolve()
            if full_path and candidate.is_file() and candidate.is_relative_to(ui_dist.resolve()):
                return FileResponse(candidate)
            index_html = ui_dist / "index.html"
            if index_html.is_file():
                return FileResponse(index_html)
        return HTMLResponse(_FALLBACK_SPLASH_HTML)

    return app


def make_stdlib_handler(engine: StudioEngine):
    """Zero-dependency `BaseHTTPRequestHandler` serving the identical REST + static UI contract."""
    ui_dist = (engine.repo_root / "ui" / "dist").resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return  # keep console clean during 150ms status polling

        def _send_json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        def _send_file(self, path: Path, content_type=None):
            ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path

            if route == "/api/health":
                return self._send_json({"ok": True, "service": "tid-recognizer", "mode": engine.mode})
            if route == "/api/state":
                return self._send_json(engine.get_state())
            if route == "/api/cameras":
                return self._send_json({"cameras": engine.probe_cameras()})
            if route == "/api/signs":
                return self._send_json(engine.list_signs())
            if route == "/api/eval/sessions":
                return self._send_json({"sessions": engine.list_eval_sessions()})
            if route.startswith("/api/signs/") and "/video/" in route:
                parts = route[len("/api/signs/"):].split("/video/")
                word = urllib.parse.unquote(parts[0])
                vp = engine.resolve_sign_video(word, int(parts[1]))
                if vp is None:
                    return self._send_json({"detail": "Reference clip not found locally"}, HTTPStatus.NOT_FOUND)
                return self._send_file(vp, "video/mp4")
            if route == "/api/camera/stream.mjpeg":
                if not engine.capabilities["opencv"]:
                    return self._send_json({"detail": "OpenCV camera not available"}, HTTPStatus.SERVICE_UNAVAILABLE)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    for chunk in _mjpeg_generator(engine):
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            if ui_dist.exists():
                rel = route.lstrip("/")
                cand = (ui_dist / rel).resolve()
                if rel and cand.is_file() and cand.is_relative_to(ui_dist):
                    return self._send_file(cand)
                if (ui_dist / "index.html").is_file():
                    return self._send_file(ui_dist / "index.html", "text/html; charset=utf-8")

            body = _FALLBACK_SPLASH_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            route = urllib.parse.urlparse(self.path).path
            try:
                body = self._read_json()
                if route == "/api/settings":
                    return self._send_json(engine.update_settings(body))
                if route == "/api/record/start":
                    return self._send_json(engine.start_recording(target_hint=body.get("target_hint")))
                if route == "/api/record/frames":
                    return self._send_json(engine.push_browser_frames(body.get("frames", [])))
                if route == "/api/record/stop":
                    return self._send_json(engine.stop_recording(simulated_duration_s=body.get("simulated_duration_s")))
                if route == "/api/record/cancel":
                    return self._send_json(engine.cancel_recording())
                if route == "/api/check-video":
                    return self._send_json(engine.check_video_consistency(body.get("video_path", "")))
                if route == "/api/eval/start":
                    return self._send_json(engine.start_eval_session(
                        signer=body.get("signer"),
                        condition=body.get("condition"),
                        reps=body.get("reps", 1),
                        seed=body.get("seed", 0),
                    ))
                if route == "/api/eval/stop":
                    return self._send_json({"stopped": engine.stop_eval_session()})
                return self._send_json({"detail": f"Unknown route {route}"}, HTTPStatus.NOT_FOUND)
            except (ValueError, RuntimeError, FileNotFoundError) as e:
                return self._send_json({"detail": str(e)}, HTTPStatus.BAD_REQUEST)

    return Handler


def is_server_running(host, port, timeout=0.6):
    url = f"http://{host}:{port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("ok") and data.get("service") == "tid-recognizer")
    except Exception:
        return False


def main():
    os.chdir(REPO_ROOT)
    ap = argparse.ArgumentParser(description="Start the TİD Recognizer localhost studio server")
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--run", help="Initial model run folder (e.g. outputs/runs_demo/<run>)")
    ap.add_argument("--camera", type=int, help="Camera index override")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open a browser tab")
    args = ap.parse_args()

    url = f"http://{args.host}:{args.port}"
    if is_server_running(args.host, args.port):
        print(f"TİD Recognizer server already active at {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return

    engine = StudioEngine(
        repo_root=REPO_ROOT,
        config_path=args.config,
        initial_run=args.run,
        camera_index=args.camera,
    )

    if not args.no_browser:
        threading.Timer(0.45, lambda: webbrowser.open(url)).start()

    run_label = (engine.active_run_meta or {}).get("name", engine.mode)
    print(f"TİD Recognizer Studio -> {url}  [mode: {engine.mode} | model: {run_label}]")

    if engine.capabilities["fastapi"]:
        import uvicorn

        app = create_fastapi_app(engine)
        try:
            uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        finally:
            engine.stop_camera()
    else:
        httpd = ThreadingHTTPServer((args.host, args.port), make_stdlib_handler(engine))
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
            engine.stop_camera()


if __name__ == "__main__":
    main()
