import numpy as np
import pytest

from tsl.features import N_FEATURES, ClipFailed, clip_features, normalise, resample_indices


def fake_raw(F=10, size=(512, 512), hands=True):
    rng = np.random.default_rng(0)
    pose = rng.uniform(0.3, 0.7, (F, 33, 4)).astype(np.float32)
    pose[:, 11, :2] = [0.6, 0.4]  # subject's left shoulder
    pose[:, 12, :2] = [0.4, 0.4]  # right shoulder -> width 0.2, centre (0.5, 0.4)
    hand = rng.uniform(0.3, 0.7, (F, 21, 3)).astype(np.float32)
    nan_hand = np.full((F, 21, 3), np.nan, np.float32)
    return dict(left_hand=hand if hands else nan_hand, right_hand=nan_hand.copy(), pose=pose,
                image_size=np.array(size))


def test_resample_indices():
    assert resample_indices(5, 3).tolist() == [0, 2, 4]
    assert resample_indices(2, 4).tolist() == [0, 0, 1, 1]  # short clips repeat frames


def test_shapes_and_flags():
    feats = clip_features(fake_raw(), 48)
    assert feats.shape == (48, N_FEATURES) == (48, 100)
    assert np.all(feats[:, -2] == 1) and np.all(feats[:, -1] == 0)  # left present, right missing
    assert np.all(feats[:, 42:84] == 0)                              # missing right hand -> zeros
    assert np.isfinite(feats).all()


def test_shoulder_normalisation():
    feats = normalise(fake_raw())
    pose = feats[:, 84:98].reshape(-1, 7, 2)
    np.testing.assert_allclose(pose[:, 1], [[0.5, 0.0]] * 10, atol=1e-6)   # left shoulder: +half width
    np.testing.assert_allclose(pose[:, 2], [[-0.5, 0.0]] * 10, atol=1e-6)  # right shoulder


def test_aspect_correction():
    # identical pixel geometry in 640x480 and 512x512: shoulders 128 px apart, a hand point
    # 64 px right of and 32 px below the shoulder midpoint -> same normalised (0.5, 0.25) in both
    def raw_px(w, h):
        raw = fake_raw(F=2, size=(w, h))
        cx, cy = 256, 200
        raw["pose"][:, 11, :2] = [(cx + 64) / w, cy / h]
        raw["pose"][:, 12, :2] = [(cx - 64) / w, cy / h]
        raw["left_hand"][:, 0, :2] = [(cx + 64) / w, (cy + 32) / h]
        return raw
    for w, h in [(640, 480), (512, 512)]:
        np.testing.assert_allclose(normalise(raw_px(w, h))[:, 0:2], [[0.5, 0.25]] * 2, atol=1e-5)


def test_missing_shoulders_carry_forward_and_fail():
    raw = fake_raw()
    raw["pose"][:3, 11] = np.nan  # first frames missing -> back-filled
    assert np.isfinite(normalise(raw)).all()
    raw["pose"][:, 11] = np.nan
    with pytest.raises(ClipFailed):
        normalise(raw)


def test_model_output_shape():
    from tsl.models import build_model
    m = build_model("m0", 48, N_FEATURES, 20)
    assert m(np.zeros((2, 48, N_FEATURES), np.float32)).shape == (2, 20)


def test_live_summary():
    from tsl.evaluate import live_summary
    labels = ["a", "b", "c"]
    trials = [dict(target="a", predicted="a", status="ok", latency_s="0.4", signer="x", condition="bright"),
              dict(target="a", predicted="b", status="ok", latency_s="0.6", signer="x", condition="dim"),
              dict(target="b", predicted="b", status="ok", latency_s="0.5", signer="y", condition="bright"),
              dict(target="c", predicted="", status="no_hand", latency_s="0.5", signer="y", condition="dim"),
              dict(target="c", predicted="", status="too_short", latency_s="", signer="y", condition="dim")]
    r = live_summary(trials, labels)
    assert r["n_trials"] == 4 and r["n_correct"] == 2 and r["no_prediction"] == 1  # too_short excluded
    assert r["accuracy"] == 0.5 and r["per_class"]["c"]["recall"] == 0.0
    assert r["accuracy_by_condition"] == {"bright": 1.0, "dim": 0.0}
    assert r["latency_s"]["median"] == 0.5
    lo, hi = r["accuracy_ci95"]
    assert 0 < lo < 0.5 < hi < 1


def test_m1_shape_size_and_reload(tmp_path):
    import keras
    from tsl.models import build_model
    m1 = build_model("m1", 48, N_FEATURES, 20)
    x = np.random.default_rng(0).normal(size=(2, 48, N_FEATURES)).astype(np.float32)
    assert m1(x).shape == (2, 20)
    assert m1.count_params() <= build_model("m0", 48, N_FEATURES, 20).count_params() / 3  # O2
    att = m1.layers[2]
    w = keras.ops.convert_to_numpy(att.weights_over_time(m1.layers[1](m1.layers[0](x))))
    np.testing.assert_allclose(w.sum(1), 1.0, rtol=1e-5)  # attention sums to 1 over time
    m1.save(tmp_path / "m1.keras")
    again = keras.models.load_model(tmp_path / "m1.keras")
    np.testing.assert_allclose(again.predict(x, verbose=0), m1.predict(x, verbose=0), rtol=1e-5)


def test_streaming_extractor_matches_batch():  # SW-05 / PRE-07
    from types import SimpleNamespace
    from tsl.landmarks import FrameExtractor, extract_frames

    class StubHolistic:
        def __init__(self):
            self.closed = False

        def process(self, rgb):
            v = float(rgb.mean()) / 255.0
            hand = SimpleNamespace(landmark=[SimpleNamespace(x=v, y=0.4, z=0.0) for _ in range(21)])
            pose = SimpleNamespace(landmark=[
                SimpleNamespace(x=0.6 if i == 11 else (0.4 if i == 12 else v), y=0.4, z=0.0, visibility=1.0)
                for i in range(33)
            ])
            return SimpleNamespace(left_hand_landmarks=hand if v > 0.2 else None,
                                   right_hand_landmarks=None, pose_landmarks=pose)

        def close(self):
            self.closed = True

    rng = np.random.default_rng(7)
    frames = [rng.integers(0, 255, size=(64, 80, 3), dtype=np.uint8) for _ in range(12)]
    batch_raw = extract_frames(frames, holistic=StubHolistic())

    stub = StubHolistic()
    with FrameExtractor(holistic=stub) as ext:
        statuses = [ext.process(f) for f in frames]
        stream_raw = ext.finish()

    assert stub.closed and len(ext.frame_ms) == 12 and statuses[-1]["n_frames"] == 12
    for key in ("left_hand", "right_hand", "pose", "image_size"):
        np.testing.assert_allclose(stream_raw[key], batch_raw[key], equal_nan=True)


def test_diagnostics_timeline_and_kinematics():
    from tsl.diagnostics import analyze_clip

    raw = fake_raw(F=24, size=(640, 480), hands=True)
    raw["left_hand"][5:9] = np.nan  # simulate O5 dropped-hand span
    raw["pose"][:, [13, 14], 1] = 0.6  # both elbows y
    raw["pose"][:, [15, 16], 1] = 0.7  # rest pose by default (wrists below elbows)
    raw["pose"][4:20, 15, 1] = 0.35    # active gesture frames 4..19 (left wrist above elbow)

    labels = ["selam", "yardim", "hastane", "tamam"]

    class StubModel:
        def predict(self, batch, verbose=0):
            # Deterministic softmax from batch mean per feature slice
            logits = np.stack([
                batch[:, :, 0].mean(1) + 1.2,
                batch[:, :, 1].mean(1) + 0.4,
                batch[:, :, -2].mean(1),
                np.zeros(len(batch), dtype=np.float32),
            ], axis=1)
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

    out = analyze_clip(raw, StubModel(), labels, seq_len=48, duration_s=1.8, frame_ms=[12.0] * 24, n_slices=8)
    assert out["predicted"] in labels and 0.0 <= out["confidence"] <= 1.0
    # Final timeline slice must match full-clip predicted probabilities exactly
    final_slice = out["timeline"]["matrix"][-1]
    full_by_idx = {p["index"]: p["prob"] for p in out["probabilities"]}
    for idx, prob in enumerate(final_slice):
        assert abs(prob - full_by_idx[idx]) <= 1e-4

    kin = out["kinematics"]
    assert kin["tracking"]["left_drop_frames"] == 4
    assert kin["tracking"]["right_drop_frames"] == 24
    assert kin["activity"]["lead_idle_frames"] == 4 and kin["activity"]["trail_idle_frames"] == 4
    # Absent right hand must never produce fake (0, 0) wrist-trail coordinates
    assert all(pt is None for pt in kin["skeleton"]["right_wrist_trail"])
    assert out["latency"]["mediapipe"]["n_frames"] == 24


def test_augment_perturbations():  # PRE-06 / ROB-01
    from tsl.augment import coord_noise, hand_dropout, mirror
    from tsl.features import clip_features

    rng = np.random.default_rng(0)
    F = 40
    raw = dict(left_hand=rng.random((F, 21, 3)), right_hand=rng.random((F, 21, 3)),
               pose=rng.random((F, 33, 4)), image_size=np.array([640, 480]))
    raw["left_hand"][5:9] = np.nan                       # a real missed detection
    X = clip_features(raw, 32)[None]

    np.testing.assert_allclose(mirror(mirror(X)), X)    # mirroring twice is the identity
    m = mirror(X)
    np.testing.assert_allclose(m[..., 42:84], X[..., 0:42] * np.tile([-1.0, 1.0], 21))  # left -> right, x negated
    np.testing.assert_allclose(m[..., 98], X[..., 99])

    d = hand_dropout(X, 1.0, rng)                        # p = 1: both hands missing everywhere
    assert not d[..., :84].any() and not d[..., 98:].any()
    np.testing.assert_allclose(d[..., 84:98], X[..., 84:98])  # pose untouched
    np.testing.assert_allclose(hand_dropout(X, 0.0, rng), X)

    n = coord_noise(X, 0.05, rng)
    missing = X[0, :, 98] == 0
    assert missing.any() and not n[0, missing, :42].any()     # missing hands stay zero
    assert np.abs(n - X).max() > 0


def test_hand_dropout_dataset_changes_per_epoch():
    from tsl.train import HandDropoutData

    X = np.ones((10, 8, 100), dtype=np.float32)
    y = np.arange(10)
    ds = HandDropoutData(X, y, batch_size=4, p=0.5, seed=0)
    assert len(ds) == 3 and ds[2][0].shape[0] == 2
    first = ds.X_epoch.copy()
    ds.on_epoch_end()
    assert not np.array_equal(first, ds.X_epoch) and sorted(ds.y_epoch) == list(range(10))


def test_eval_plan_120_trials():  # LIVE-01 / D-16
    from collections import Counter
    from tsl.realtime import eval_plan

    labels = [f"s{i}" for i in range(21)]
    blocks = [eval_plan(labels, 1, 9, b, seed=b) for b in (1, 2, 3, 4)]
    assert all(len(p) == 30 and set(p) == set(labels) for p in blocks)
    totals = Counter(w for p in blocks for w in p)
    assert sum(totals.values()) == 120 and set(totals.values()) == {5, 6}
    assert eval_plan(labels, 2) != eval_plan(labels, 2, seed=1) and len(eval_plan(labels, 2)) == 42


def test_eval_plan_extras_only_matches_full_block():  # D-16: the missing extras are exactly those of the block
    from collections import Counter
    from tsl.realtime import eval_plan

    labels = [f"s{i}" for i in range(21)]
    for b in (1, 2, 3, 4):
        full, only = Counter(eval_plan(labels, 1, 9, b, seed=b)), Counter(eval_plan(labels, 0, 9, b, seed=b))
        assert sum(only.values()) == 9 and full - Counter(labels) == only
