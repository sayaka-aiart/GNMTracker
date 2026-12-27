"""Paired capture, CPU mapper, channel selection and output consistency."""

import json
from dataclasses import replace

import numpy as np
import pytest

from src.calibration import GAZE, Profile
from src.comparison import Capture, Comparison, save_comparison
from src.direct_mapper import DirectMapper, MapperOverride
from src.iphone import parse_packet
from src.mapper_data import TRAIN_FILE
from src.mapper_train import Take, fit, read_take, train_files
from src.outputs import INDEX, NAMES, Motion
from src.resample import between
from src.response import native_profile

JAW = INDEX["jawOpen"]
LEFT = INDEX["eyeBlinkLeft"]
RIGHT = INDEX["eyeBlinkRight"]
PUFF = INDEX["cheekPuff"]


def take(seed, n=600):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 383), "f")
    x[:, :3] = rng.uniform(-1, 1, size=(n, 3))
    y = np.zeros((n, 52), "f")
    y[:, JAW] = 0.1 + np.maximum(x[:, 0], 0) * 0.8
    y[:, LEFT] = 0.5 + x[:, 1] * 0.42
    y[:, PUFF] = 0.4 + x[:, 2] * 0.36
    y[:, GAZE[0, 0]] = np.maximum(x[:, 0], 0) * 0.30
    y[:, GAZE[0, 1]] = np.maximum(-x[:, 0], 0) * 0.35
    y[:, RIGHT] = np.nan
    ref = np.zeros((n, 52), "f")
    ref[:, PUFF] = y[:, PUFF]  # standard is already optimal
    return Take(f"{seed:064d}", x, y, ref, np.arange(n) * (1000 / 60))


def export(tmp, seed):
    t = take(seed)
    cap = Capture()
    cap.training = True
    for i, ms in enumerate(t.ms):
        m = Motion.rest()
        m.blend[:] = 0.6  # an active override must never become the reference
        cap.web(
            ms / 1000 + 0.04,
            ms / 1000 + 0.025,
            i,
            m,
            True,
            expression=t.x[i],
            standard=Motion(t.reference[i], m.pose),
        )
        cap.phone(ms / 1000, np.r_[100 * t.y[i], np.zeros(12)])
    rec = cap.read(0, 15)
    return save_comparison(tmp, Comparison(rec, 40), training=True) / TRAIN_FILE


def test_aligned_export_preserves_axes_and_missing_channels(tmp_path):
    cap = Capture()
    m = Motion.rest()
    m.blend[LEFT] = 0.8
    m.cheeks = np.array([0.2, 0.7])
    cap.training = True
    x = np.arange(383, dtype="f") * 0.01
    for i, stamp in enumerate([0.12, 0.14, 0.17, 0.32, 0.42, 0.52]):
        cap.web(
            stamp, stamp - 0.016, i, m, i != 3, expression=None if i == 4 else x, iphone_axes=False
        )
    x[:] = 999  # capture must own a snapshot
    for stamp, v in ((0.10, 20), (0.14, 80), (0.30, 45), (0.40, 50), (0.50, 55)):
        cap.phone(stamp, parse_packet(f"jawOpen-{v}|".encode()))
    c = Comparison(cap.read(0, 1), 20, center=True)
    dest = save_comparison(tmp_path, c, training=True)
    data = read_take(dest / TRAIN_FILE)
    # No crossing the outage, missing fit, or lost face. Middle row interpolated.
    assert data.x.shape == (3, 383)
    assert data.x.max() < 4
    assert data.y.shape == (3, 52)
    np.testing.assert_allclose(data.y[:, JAW], [0.20, 0.50, 0.55])
    assert np.isnan(data.y[:, LEFT]).all()
    np.testing.assert_allclose(data.reference[:, RIGHT], 0.8)
    np.testing.assert_allclose(data.reference[:, PUFF], 0.7)
    with np.load(dest / TRAIN_FILE, allow_pickle=False) as f:
        assert f["frame"].tolist() == [0, 1, 5]
        assert f["valid"].sum() == 3
        assert np.allclose(f["target_ms"], f["ready_ms"] - 20)
        assert set(f.files) == {
            "recording",
            "schema",
            "channels",
            "gnm",
            "arkit",
            "valid",
            "gain",
            "standard",
            "capture_ms",
            "ready_ms",
            "target_ms",
            "frame",
            "lag_ms",
        }
    info = json.loads((dest / "comparison.json").read_text("utf8"))["mapper_training"]
    assert info["pairs"] == 3 and info["complete_pairs"] == 0
    assert not (save_comparison(tmp_path, c) / TRAIN_FILE).exists()


def test_training_off_no_camera_or_invalid_input(tmp_path):
    cap = Capture()
    cap.web(0, 0, 0, Motion.rest(), True, expression=np.zeros(383))
    cap.training = True
    for i, x in enumerate([None, np.full(383, np.nan), np.ones(382)], 1):
        cap.web(i, i, i, Motion.rest(), True, expression=x)
    for i in range(4):
        cap.phone(i, np.ones(64))
    assert all(s.observation is None for s in cap.webcam)
    out = save_comparison(tmp_path, Comparison(cap.read(0, 4), 0), training=True)
    assert not (out / TRAIN_FILE).exists()
    assert json.loads((out / "comparison.json").read_text())["mapper_training"]["pairs"] == 0


def test_fit_save_reload_partial_labels_and_duplicate_export(tmp_path):
    a, b = export(tmp_path, 12), export(tmp_path, 14)
    with pytest.raises(ValueError, match="同じ記録"):
        train_files([a, a])
    model = train_files([a, b])
    assert model.report["split"] == "recording"
    assert model.report["train"] == 600 and model.report["validation"] == 600
    assert model.report["complete49"] == 0
    assert model.report["channels"]["jawOpen"]["direct"]["r"] > 0.98
    assert model.approved[JAW] and model.approved[LEFT]
    assert not model.trained[RIGHT] and not model.approved[PUFF]
    assert model.trained[GAZE[0, 0]] and not model.approved[GAZE].any()
    assert model.report["channels"]["cheekPuff"]["standard"]["mae"] < 1e-6
    p = tmp_path / "learned.npz"
    model.save(p)
    check = DirectMapper.load(p)
    for x in take(3, 4).x:
        v = check.predict(x)
        assert v.shape == (52,) and v.min() >= 0 and v.max() <= 1
        np.testing.assert_allclose(v, model.predict(x))
    with pytest.raises(ValueError):
        model.save(a)
    assert check.predict(np.full(383, np.nan)) is None
    with pytest.raises(ValueError):
        DirectMapper.load(a)


def test_time_holdout_excludes_gap_and_no_leak():
    src = take(4)
    m = fit([src], kind="iphone")
    assert m.report["train"] == 420 and m.report["validation"] == 150
    src.x[420:, :] = 0.9
    src.y[420:, JAW] = 0.87
    other = fit([src], kind="iphone")
    np.testing.assert_array_equal(m.center, other.center)
    np.testing.assert_array_equal(m.weights, other.weights)
    assert not other.approved[JAW]
    with pytest.raises(ValueError):
        fit([take(5, 120)], kind="iphone")


def test_direct_all_52_outputs_and_proxy_is_never_auto_selected():
    t = take(5)
    y = np.random.default_rng(99).uniform(0, 1, (600, len(NAMES))).astype("f")
    model = fit([replace(t, y=y)], kind="video_proxy")
    assert model.trained.all() and not model.approved.any()
    assert model.predict(t.x[0]).shape == (52,)
    with pytest.raises(ValueError):
        MapperOverride(model)


def test_selected_side_gain_and_trial_pose_consistency():
    t = take(1)
    model = fit([t, take(8)], kind="iphone")
    m = Motion.rest()
    m.cheeks = np.array([0.3, 0.6])
    m.blend[RIGHT] = 0.3
    m.gaze_scale = np.ones((2, 4))
    override = MapperOverride(model)
    x = t.x[1]
    profile = Profile(iphone_axes=True)
    profile.gains[LEFT] = 0.5
    out = override.apply(m, x, native_profile(profile))
    assert out.blend[LEFT] == pytest.approx(model.predict(x)[LEFT] / 2)
    assert out.blend[RIGHT] == 0.3 and out.cheeks is m.cheeks
    assert m.blend[LEFT] == 0 and out.pose is m.pose
    assert override.apply(m, None, profile) is m
    reversed_output = override.apply(m, x, Profile(iphone_axes=False))
    assert reversed_output.blend[RIGHT] == pytest.approx(model.predict(x)[LEFT])
    full = MapperOverride(model, trial=True).apply(m, x, Profile(iphone_axes=True))
    assert full.cheeks[0] == pytest.approx(full.cheeks[1] * 0.5)
    assert max(full.cheeks) == pytest.approx(full.blend[PUFF])
    assert parse_packet(full.packet())[PUFF] == round(full.blend[PUFF] * 100)
    assert m.pose.sum() == 0
    np.testing.assert_allclose(between(full, full, 0.5).blend, full.blend, atol=1e-6)


def test_refuse_bad_weights(tmp_path):
    model = fit([take(9)], kind="iphone")
    p = tmp_path / "bad.npz"
    for bad in [
        replace(model, bias=np.full(52, np.nan)),
        replace(model, weights=np.ones((2, 52))),
        replace(model, scale=np.zeros(383)),
        replace(model, approved=np.ones(52, bool)),
    ]:
        bad.save(p)
        with pytest.raises(ValueError):
            DirectMapper.load(p)


def test_gain_is_saved_in_canonical_order_and_used_to_select_channels(tmp_path):
    p = Profile(iphone_axes=True, strength=55)
    p.gains[LEFT], p.gains[RIGHT] = 0.25, 1.0
    cap = Capture()
    cap.training = True
    cap.web(
        1,
        0.99,
        1,
        Motion.rest(),
        True,
        expression=np.zeros(383),
        profile=native_profile(p),
        iphone_axes=True,
    )
    cap.phone(1, np.ones(64))
    dest = save_comparison(tmp_path, Comparison(cap.read(0, 2), 0), training=True)
    rec = read_take(dest / TRAIN_FILE)
    np.testing.assert_allclose(rec.gain[0, [LEFT, RIGHT]], [0.125, 0.5])
    test = take(7)
    gain = np.ones_like(test.y)
    gain[:, LEFT] = 0
    checked = fit([take(1), replace(test, gain=gain)], kind="iphone")
    assert checked.trained[LEFT] and not checked.approved[LEFT]
    assert checked.report["channels"]["eyeBlinkLeft"]["direct"]["r"] is None


def test_pooled_guard_rejects_relative_amplitude_regression():
    def amplitude_example(seed):
        data = take(seed)
        y = np.nan_to_num(data.y)
        # Many correctly timed channels at half the phone amplitude. Replacing
        # just one with a much larger signal distorts the pooled score.
        y[:, :18] = np.tile(y[:, [LEFT]], (1, 18))
        ref = y * 0.5
        ref[:, JAW] += 0.075 * (1 + data.x[:, 1])
        return replace(data, y=y, reference=ref)

    m = fit([amplitude_example(4), amplitude_example(9)], kind="iphone")
    r = m.report
    assert r["complete49"] == 600
    assert r["selected49"]["r"] >= r["standard49"]["r"]
    assert r["channels"]["jawOpen"].get("reason") == "pooled49"
    assert not m.approved[JAW]


def test_incomplete_gaze_pair_keeps_eye_tracking():
    t = take(1)
    m = fit([t], kind="iphone")
    m.trained[GAZE[0, 0]] = False
    base = Motion.rest()
    base.blend[GAZE[0, 1]] = 0.42
    output = MapperOverride(m, trial=True).apply(base, t.x[1], Profile(iphone_axes=True))
    np.testing.assert_equal(output.blend[GAZE], base.blend[GAZE])


def test_unseen_evaluation_never_refits_or_reselects(tmp_path):
    from tools.evaluate_mapper import evaluate

    a, b, c = [export(tmp_path, seed) for seed in (3, 8, 12)]
    model = train_files([a, b])
    before = model.approved.copy()
    for path in [a, b]:
        with pytest.raises(ValueError, match="別の比較記録"):
            evaluate(model, read_take(path))
    result = evaluate(model, read_take(c))
    assert result["rows"] == 600
    assert result["channels"]["jawOpen"]["selected"]["r"] > 0.98
    assert result["channels"]["cheekPuff"]["selected"]["mae"] < 1e-6
    assert result["complete49"] == 0 and result["selected49"]["r"] is None
    np.testing.assert_array_equal(before, model.approved)


def test_cross_validated_refit_uses_all_rows_but_scores_only_held_out_predictions(tmp_path):
    from src.mapper_train import _score
    from tools.evaluate_mapper import evaluate

    takes = [take(i, 220 + i) for i in (2, 4, 6)]
    gains = np.ones_like(takes[0].y)
    gains[:, JAW] = 0.6
    takes[0] = replace(takes[0], gain=gains)
    model = fit(takes, kind="iphone", refit_all=True)
    report = model.report
    assert report["split"] == "leave_one_recording_out"
    assert report["train"] == report["validation"] == 672
    assert report["training_recordings"] == [t.recording for t in takes]
    assert model.approved[JAW] and not model.approved[GAZE].any()
    assert not model.trained[RIGHT]
    expected = []
    for i, held in enumerate(takes):
        fold = fit(takes[:i] + takes[i + 1 :] + [held], kind="iphone")
        pred = np.stack([fold.predict(x) for x in held.x])
        if held.gain is not None:
            pred *= held.gain
        expected.append(pred[:, JAW])
        with pytest.raises(ValueError, match="別の比較記録"):
            evaluate(model, held)
    truth = np.concatenate([t.y[:, JAW] for t in takes])
    assert report["channels"]["jawOpen"]["direct"] == pytest.approx(
        _score(np.concatenate(expected), truth), abs=1e-6
    )
    # Only the deployable weights use all labels. Compare to a separate full fit.
    reference = fit(takes + [take(19)], kind="iphone")
    np.testing.assert_array_equal(model.center, reference.center)
    np.testing.assert_array_equal(model.weights, reference.weights)
    path = tmp_path / "full.npz"
    model.save(path)
    restored = DirectMapper.load(path)
    assert restored.report == report
    assert evaluate(restored, take(27))["rows"] == 600


def test_cross_validation_rejects_repeats_and_unvalidated_channels():
    a, b = take(6), take(8)
    with pytest.raises(ValueError, match="同じ記録"):
        fit([a, a], kind="iphone", refit_all=True)
    with pytest.raises(ValueError, match="2件以上"):
        fit([a], kind="iphone", refit_all=True)
    with pytest.raises(ValueError, match="150組"):
        fit([a, take(3, 120)], kind="iphone", refit_all=True)
    b.y[:, JAW] = np.nan
    model = fit([a, b], kind="iphone", refit_all=True)
    assert model.trained[JAW] and not model.approved[JAW]
    assert model.report["channels"]["jawOpen"]["direct"] is None
    assert model.approved[LEFT]


def test_only_explicit_normal_selection_persists_and_reset_keeps_original(tmp_path):
    from src.mapper_ui import STARTUP_FILE, remember_mapper, startup_mapper

    cfg = {}
    model = fit([take(2), take(8)], kind="iphone", refit_all=True)
    saved = tmp_path / STARTUP_FILE
    trial = MapperOverride(model, trial=True)
    selected = MapperOverride(model)
    remember_mapper(tmp_path, cfg, trial, True)
    assert startup_mapper(tmp_path, cfg) is None and not saved.exists()
    remember_mapper(tmp_path, cfg, selected, True)
    previous = saved.read_bytes()
    remember_mapper(tmp_path, cfg, trial, True)
    restored = startup_mapper(tmp_path, cfg)
    assert not restored.trial and saved.read_bytes() == previous
    np.testing.assert_array_equal(restored.mask, model.approved)
    remember_mapper(tmp_path, cfg, None, False)
    assert startup_mapper(tmp_path, cfg) is None and saved.read_bytes() == previous
    remember_mapper(tmp_path, cfg, selected, False)
    assert startup_mapper(tmp_path, cfg) is None
