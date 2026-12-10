"""Time-resolved explainability, kinematics, tracking health and latency telemetry.

Used by the localhost UI and analysis scripts after a clip is recorded. Everything here
consumes the canonical `raw` landmarks dict and `tsl.features.normalise` / `resample_indices`
so no preprocessing is ever duplicated (PRE-07).

Primary prediction runs first via `predict_with_timing` so post-stop latency (O3 / EVAL-07)
is measured cleanly before any multi-slice timeline diagnostics are computed.
"""
import time

import numpy as np

from tsl.features import L_SHOULDER, POSE_IDX, R_SHOULDER, normalise, resample_indices

L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 13, 14, 15, 16


def _predict_batch(model, batch):
    """Run `model` on `(B, T, F)` float32 input. Supports Keras models and callable test stubs."""
    if hasattr(model, "predict"):
        return np.asarray(model.predict(batch, verbose=0), dtype=np.float32)
    return np.asarray(model(batch), dtype=np.float32)


def summarize_frame_ms(frame_ms):
    if not frame_ms:
        return None
    arr = np.asarray(frame_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "total_ms": round(float(arr.sum()), 2),
        "n_frames": int(len(arr)),
    }


def predict_with_timing(raw, model, seq_len, frame_ms=None, t_stop_perf=None):
    """Run the primary clip prediction and record the EVAL-07 latency breakdown (in ms).

    Raises ValueError('no hand detected') or tsl.features.ClipFailed just like `realtime.predict_frames`.
    Returns (probs, feats, norm_feats, latency).
    """
    t0 = time.perf_counter()
    no_hands = bool(np.isnan(raw["left_hand"]).all() and np.isnan(raw["right_hand"]).all())
    if no_hands:
        raise ValueError("no hand detected")

    t_norm0 = time.perf_counter()
    norm_feats = normalise(raw)
    feats = norm_feats[resample_indices(len(norm_feats), seq_len)]
    normalise_ms = (time.perf_counter() - t_norm0) * 1000.0

    t_fwd0 = time.perf_counter()
    probs = _predict_batch(model, feats[None])[0]
    model_forward_ms = (time.perf_counter() - t_fwd0) * 1000.0

    t_end = time.perf_counter()
    post_stop_ms = (t_end - (t_stop_perf if t_stop_perf is not None else t0)) * 1000.0

    latency = {
        "normalise_ms": round(normalise_ms, 2),
        "model_forward_ms": round(model_forward_ms, 2),
        "post_stop_ms": round(post_stop_ms, 2),
        "o3_target_ms": 500.0,
        "mediapipe": summarize_frame_ms(frame_ms),
    }
    return probs, feats, norm_feats, latency


def probability_timeline(norm_feats, model, label_names, seq_len=48, n_slices=16, duration_s=None, top_k=5):
    """Evaluate K growing prefixes of `norm_feats` (F, 100) in a single batched forward pass.

    Each prefix `norm_feats[:end_f]` is resampled to `seq_len` with `PRE-03` index selection.
    Because the final slice uses `end_f == F`, its probabilities exactly equal the full-clip prediction.
    """
    t0 = time.perf_counter()
    F = len(norm_feats)
    dur = float(duration_s) if duration_s and duration_s > 0 else round(F / 30.0, 3)
    k = max(1, min(int(n_slices), F))
    start_f = max(1, round(F / k))
    ends = np.unique(np.round(np.linspace(start_f, F, k)).astype(int))
    if ends[-1] != F:
        ends = np.append(ends, F)

    batch = np.stack([norm_feats[:end_f][resample_indices(int(end_f), seq_len)] for end_f in ends]).astype(np.float32)
    probs_mat = _predict_batch(model, batch)  # (K, C)

    # Rank top contenders by a blend of final probability and peak probability across the gesture
    final_probs = probs_mat[-1]
    peak_probs = probs_mat.max(axis=0)
    rank_score = final_probs + 0.35 * peak_probs
    top_idx = np.argsort(rank_score)[::-1][: min(top_k, len(label_names))]

    times_s = [round(float(end_f / F * dur), 3) for end_f in ends]
    top_classes = [
        {
            "index": int(idx),
            "label": label_names[int(idx)],
            "final_prob": round(float(final_probs[idx]), 4),
            "peak_prob": round(float(peak_probs[idx]), 4),
            "series": [round(float(v), 4) for v in probs_mat[:, idx]],
        }
        for idx in top_idx
    ]
    return {
        "times_s": times_s,
        "frame_counts": [int(e) for e in ends],
        "labels": list(label_names),
        "matrix": [[round(float(p), 4) for p in row] for row in probs_mat],
        "top_classes": top_classes,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def extract_attention_weights(model, feats):
    """Extract M1 temporal attention weights (T,) summing to 1.0, or None if the model has no AttentionPool."""
    layers = getattr(model, "layers", None)
    if not layers:
        return None
    att_idx = next((i for i, lyr in enumerate(layers) if hasattr(lyr, "weights_over_time")), None)
    if att_idx is None:
        return None

    x = feats[None].astype(np.float32)
    for lyr in layers[:att_idx]:
        # Skip standalone InputLayer objects if exposed in `.layers`; apply computational layers in inference mode
        if lyr.__class__.__name__ == "InputLayer":
            continue
        try:
            x = lyr(x, training=False)
        except TypeError:
            x = lyr(x)
    w = layers[att_idx].weights_over_time(x)
    if hasattr(w, "numpy"):
        w_np = w.numpy()[0]
    else:
        w_np = np.asarray(w)[0]
    return [round(float(v), 5) for v in w_np]


def _hand_speed(hand_norm_xy, present, fps):
    """Mean per-landmark speed (in shoulder-widths/s) across consecutive detected frames."""
    F = len(hand_norm_xy)
    speed = np.zeros(F, dtype=np.float32)
    if F < 2:
        return speed
    both_valid = present[1:] & present[:-1]
    disp = np.linalg.norm(hand_norm_xy[1:] - hand_norm_xy[:-1], axis=2).mean(axis=1)  # (F-1,)
    speed[1:] = np.where(both_valid, disp * float(fps), 0.0)
    return speed


def kinematics_and_tracking(raw, norm_feats, seq_len=48, duration_s=None):
    """Compute per-frame tracking health (O5), D-07 idle/active spans, hand velocity, and 2D resampled skeleton."""
    F = len(norm_feats)
    dur = float(duration_s) if duration_s and duration_s > 0 else round(F / 30.0, 3)
    fps = F / dur if dur > 0 else 30.0

    left_present = (~np.isnan(raw["left_hand"][..., :2]).any(axis=(1, 2)))
    right_present = (~np.isnan(raw["right_hand"][..., :2]).any(axis=(1, 2)))
    shoulders = raw["pose"][:, [L_SHOULDER, R_SHOULDER], :2]
    shoulders_present = (~np.isnan(shoulders).any(axis=(1, 2)))

    # D-07 active-frame rule: either wrist raised above its elbow (smaller image y)
    pose_xy = raw["pose"][..., :2]
    l_raised = (~np.isnan(pose_xy[:, [L_WRIST, L_ELBOW]]).any(axis=(1, 2))) & (
        pose_xy[:, L_WRIST, 1] < pose_xy[:, L_ELBOW, 1]
    )
    r_raised = (~np.isnan(pose_xy[:, [R_WRIST, R_ELBOW]]).any(axis=(1, 2))) & (
        pose_xy[:, R_WRIST, 1] < pose_xy[:, R_ELBOW, 1]
    )
    active = l_raised | r_raised
    active_idx = np.flatnonzero(active)
    lead_idle, trail_idle = (int(active_idx[0]), int(F - 1 - active_idx[-1])) if len(active_idx) else (F, 0)

    # Unpack normalised coordinates from norm_feats (F, 100): left (0:42), right (42:84), pose (84:98)
    left_xy = norm_feats[:, 0:42].reshape(F, 21, 2)
    right_xy = norm_feats[:, 42:84].reshape(F, 21, 2)
    pose_sel_xy = norm_feats[:, 84:98].reshape(F, len(POSE_IDX), 2)

    left_speed = _hand_speed(left_xy, left_present, fps)
    right_speed = _hand_speed(right_xy, right_present, fps)
    l_energy, r_energy = float(left_speed.sum()), float(right_speed.sum())
    dominant = "right" if r_energy > l_energy else "left"

    frame_times = [round(float((i + 0.5) / F * dur), 3) for i in range(F)]

    # Resampled T=48 2D skeleton & wrist trails (masking absent hands with None so trails never snap to (0,0))
    r_idx = resample_indices(F, seq_len)
    res_times = [round(float(i / max(F - 1, 1) * dur), 3) for i in r_idx]
    res_lp = left_present[r_idx]
    res_rp = right_present[r_idx]
    res_left = left_xy[r_idx]
    res_right = right_xy[r_idx]
    res_pose = pose_sel_xy[r_idx]

    def _pt_or_none(pt, ok):
        return [round(float(pt[0]), 4), round(float(pt[1]), 4)] if ok else None

    skeleton_frames = [
        {
            "t": res_times[t],
            "pose": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in res_pose[t]],
            "left_hand": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in res_left[t]] if res_lp[t] else None,
            "right_hand": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in res_right[t]] if res_rp[t] else None,
        }
        for t in range(seq_len)
    ]

    return {
        "n_raw_frames": int(F),
        "duration_s": round(dur, 3),
        "fps_effective": round(float(fps), 1),
        "frame_times_s": frame_times,
        "tracking": {
            "left_present": [int(v) for v in left_present],
            "right_present": [int(v) for v in right_present],
            "shoulders_present": [int(v) for v in shoulders_present],
            "left_rate": round(float(left_present.mean()), 4),
            "right_rate": round(float(right_present.mean()), 4),
            "shoulders_rate": round(float(shoulders_present.mean()), 4),
            "left_drop_frames": int((~left_present).sum()),
            "right_drop_frames": int((~right_present).sum()),
        },
        "activity": {
            "active_mask": [int(v) for v in active],
            "lead_idle_frames": lead_idle,
            "trail_idle_frames": trail_idle,
            "active_fraction": round(float(active.mean()), 4),
        },
        "velocity": {
            "left_speed": [round(float(v), 4) for v in left_speed],
            "right_speed": [round(float(v), 4) for v in right_speed],
            "peak_speed": round(float(max(left_speed.max(), right_speed.max(), 0.0)), 4),
            "dominant_hand_mp": dominant,
        },
        "skeleton": {
            "seq_len": int(seq_len),
            "times_s": res_times,
            "left_wrist_trail": [_pt_or_none(res_left[t, 0], bool(res_lp[t])) for t in range(seq_len)],
            "right_wrist_trail": [_pt_or_none(res_right[t, 0], bool(res_rp[t])) for t in range(seq_len)],
            "frames": skeleton_frames,
        },
    }


def analyze_clip(raw, model, label_names, seq_len=48, duration_s=None, frame_ms=None, t_stop_perf=None, n_slices=16):
    """Full prediction + time-resolved diagnostics bundle for a recorded or replayed clip.

    Runs the primary prediction and locks in `latency` FIRST (so O3 post-stop latency is never
    inflated by chart generation), then computes the probability timeline, M1 attention weights,
    hand kinematics, tracking health, and 2D normalized skeleton replay.
    """
    probs, feats, norm_feats, latency = predict_with_timing(
        raw, model, seq_len, frame_ms=frame_ms, t_stop_perf=t_stop_perf
    )
    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])

    timeline = probability_timeline(
        norm_feats, model, label_names, seq_len=seq_len, n_slices=n_slices, duration_s=duration_s
    )
    attention = extract_attention_weights(model, feats)
    kinematics = kinematics_and_tracking(raw, norm_feats, seq_len=seq_len, duration_s=duration_s)

    return {
        "predicted": label_names[top_idx],
        "predicted_index": top_idx,
        "confidence": round(float(probs[top_idx]), 4),
        "probabilities": [
            {"index": int(i), "label": label_names[int(i)], "prob": round(float(probs[i]), 4)} for i in order
        ],
        "top3": [
            {"index": int(i), "label": label_names[int(i)], "prob": round(float(probs[i]), 4)} for i in order[:3]
        ],
        "latency": latency,
        "timeline": timeline,
        "attention": {
            "available": attention is not None,
            "times_s": kinematics["skeleton"]["times_s"],
            "weights": attention,
        },
        "kinematics": kinematics,
    }
