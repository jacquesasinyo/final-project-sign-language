"""Perturbations on feature sequences (T, N_FEATURES): training augmentation (PRE-06) and robustness tests (ROB-01).

They work on the output of `tsl.features.clip_features`, whose per-frame layout is
  [0:42] left hand 21 x (x, y) | [42:84] right hand | [84:98] pose 7 x (x, y) | [98] left present | [99] right present
with coordinates centred on the shoulder midpoint and scaled by the shoulder width. A hand that MediaPipe missed
is zeros + presence 0, so `hand_dropout` produces exactly what a missed detection produces (the shoulder-based
normalisation does not depend on the hands).
"""
import numpy as np

from tsl.features import N_FEATURES

LEFT, RIGHT, POSE = slice(0, 42), slice(42, 84), slice(84, 98)
L_FLAG, R_FLAG = 98, 99
COORDS = slice(0, 98)
# POSE_IDX order: nose, L shoulder, R shoulder, L elbow, R elbow, L wrist, R wrist -> left/right swapped
POSE_MIRROR = [0, 2, 1, 4, 3, 6, 5]
assert N_FEATURES == 100


def hand_dropout(X, p, rng):
    """Each hand of each frame goes missing independently with probability p. X: (N, T, F); returns a copy."""
    X = X.copy()
    if p <= 0:
        return X
    for block, flag in ((LEFT, L_FLAG), (RIGHT, R_FLAG)):
        drop = rng.random(X.shape[:2]) < p
        X[..., block][drop] = 0.0
        X[..., flag][drop] = 0.0
    return X


def coord_noise(X, sigma, rng):
    """Gaussian noise (std in shoulder widths) on detected coordinates; missing hands stay zero."""
    X = X.copy()
    if sigma <= 0:
        return X
    noise = rng.normal(0.0, sigma, X[..., COORDS].shape).astype(X.dtype)
    mask = np.ones(X[..., COORDS].shape, dtype=bool)
    mask[..., LEFT] = X[..., L_FLAG, None] > 0
    mask[..., RIGHT] = X[..., R_FLAG, None] > 0
    X[..., COORDS] += noise * mask
    return X


def mirror(X):
    """Horizontal mirror: negate x and swap left/right (hands, flags, pose pairs) - simulates the opposite
    dominant hand. Used only as a robustness measurement; mirroring stays off in the system (PRE-06)."""
    X = X.copy()
    X[..., COORDS][..., 0::2] *= -1.0   # x is every even coordinate (x, y pairs); -0 stays 0 for missing hands
    left, right = X[..., LEFT].copy(), X[..., RIGHT].copy()
    X[..., LEFT], X[..., RIGHT] = right, left
    X[..., [L_FLAG, R_FLAG]] = X[..., [R_FLAG, L_FLAG]]
    pose = X[..., POSE].reshape(*X.shape[:2], 7, 2)
    X[..., POSE] = pose[..., POSE_MIRROR, :].reshape(*X.shape[:2], 14)
    return X
