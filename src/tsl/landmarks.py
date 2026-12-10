"""MediaPipe Holistic landmark extraction, shared by offline caching and the live demo (PRE-07).

`FrameExtractor` (streaming, per-frame; RT-01 / O3) and `extract_frames` (batch wrapper)
are the only place MediaPipe is called. They return raw per-frame landmarks, with NaN for
anything not detected. Normalisation happens later in `tsl.features`, so the cache never
has to be rebuilt when preprocessing changes (PRE-05).

Frames are passed as given (never flipped); see docs/decisions.md D-08.
"""
import time

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - allows pure-NumPy unit tests without OpenCV installed
    cv2 = None

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover - allows unit tests with an injected Holistic stub
    mp = None

N_HAND, N_POSE = 21, 33
L_SHOULDER, R_SHOULDER = 11, 12


def _to_array(landmarks, n, with_visibility=False):
    cols = 4 if with_visibility else 3
    if landmarks is None:
        return np.full((n, cols), np.nan, dtype=np.float32)
    rows = [[p.x, p.y, p.z, p.visibility] if with_visibility else [p.x, p.y, p.z] for p in landmarks.landmark]
    return np.asarray(rows, dtype=np.float32)


def _bgr_to_rgb(frame):
    if cv2 is not None:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(frame[..., ::-1])


class FrameExtractor:
    """Per-frame MediaPipe Holistic extractor for streaming live capture and batch clips (PRE-07, O3).

    A fresh Holistic instance is created per recording/clip so tracking state never leaks between clips.
    Records per-frame MediaPipe latency in `frame_ms` (EVAL-07).
    """

    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5, holistic=None):
        if holistic is None:
            if mp is None:
                raise RuntimeError("mediapipe is not installed; activate the Python 3.12 .venv")
            holistic = mp.solutions.holistic.Holistic(
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        self._hol = holistic
        self._closed = False
        self.left, self.right, self.pose = [], [], []
        self.frame_ms = []
        self.size = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        if not self._closed and self._hol is not None:
            close_fn = getattr(self._hol, "close", None)
            if callable(close_fn):
                close_fn()
            self._closed = True

    def process(self, frame_bgr):
        """Extract landmarks for a single BGR frame and return lightweight live tracking status."""
        if self._closed:
            raise RuntimeError("FrameExtractor is already closed")
        self.size = (frame_bgr.shape[1], frame_bgr.shape[0])
        t0 = time.perf_counter()
        res = self._hol.process(_bgr_to_rgb(frame_bgr))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.frame_ms.append(dt_ms)

        lh = _to_array(res.left_hand_landmarks, N_HAND)
        rh = _to_array(res.right_hand_landmarks, N_HAND)
        ps = _to_array(res.pose_landmarks, N_POSE, with_visibility=True)
        self.left.append(lh)
        self.right.append(rh)
        self.pose.append(ps)

        shoulders_ok = bool(not np.isnan(ps[[L_SHOULDER, R_SHOULDER], :2]).any())
        return {
            "left_present": res.left_hand_landmarks is not None,
            "right_present": res.right_hand_landmarks is not None,
            "shoulders_present": shoulders_ok,
            "mediapipe_ms": round(dt_ms, 2),
            "n_frames": len(self.left),
        }

    def finish(self):
        """Close Holistic and stack all processed frames into the canonical raw landmarks dict."""
        self.close()
        if self.size is None:
            raise ValueError("No frames to process")
        return dict(
            left_hand=np.stack(self.left),
            right_hand=np.stack(self.right),
            pose=np.stack(self.pose),
            image_size=np.asarray(self.size, dtype=np.int32),
        )


def extract_frames(frames_bgr, holistic=None):
    """Run Holistic on a sequence of BGR frames (one clip / one recording).

    Delegates frame-by-frame to `FrameExtractor` so offline extraction and streaming
    live capture execute the exact same code path (PRE-07).
    Returns dict with left_hand (F,21,3), right_hand (F,21,3), pose (F,33,4: x,y,z,visibility),
    all NaN where not detected, and image_size (width, height).
    """
    with FrameExtractor(holistic=holistic) as ext:
        for frame in frames_bgr:
            ext.process(frame)
        return ext.finish()


def read_video(path):
    if cv2 is None:
        raise RuntimeError("opencv-contrib-python is not installed")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video {path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def extract_video(path):
    return extract_frames(read_video(path))
