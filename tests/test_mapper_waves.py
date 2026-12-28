"""Nonlinear terms: session-held-out selection, equal playback and file safety."""

import os
from dataclasses import replace

import numpy as np
import pytest

from src import bundled_mapper
from src.calibration import GAZE, Profile
from src.direct_mapper import (
    FOCUS,
    WAVE_SCHEMA,
    WAVED,
    DirectMapper,
    MapperOverride,
)
from src.mapper_train import (
    Take,
    _check_waves,
    _held_out,
    _regression,
    _saved_at,
    _select_waves,
    _sessions,
    fit,
)
from src.outputs import INDEX, Motion
from src.response import BLEND
from tools.export_bundled_mapper import inference_only

PUCKER = INDEX["mouthPucker"]
SMILE = INDEX["mouthSmileLeft"]
JAW = INDEX["jawOpen"]


def take(seed, saved=None, n=800):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 383), "f")
    x[:, :6] = rng.uniform(-1, 1, (n, 6))
    y = np.zeros((n, 52), "f")
    y[:, SMILE] = 0.45 + 0.4 * x[:, 0]
    y[:, JAW] = 0.45 + 0.4 * x[:, 1]
    # Only visible as a combination. No single coefficient follows it.
    y[:, PUCKER] = 0.4 + 0.08 * x[:, 0] + 0.3 * x[:, 0] * x[:, 1]
    y[:, GAZE[0, 0]] = 0.3 + 0.2 * x[:, 0] * x[:, 1]
    return Take(str(seed), x, y, np.zeros_like(y), np.arange(n) * 16.7, saved=saved)


@pytest.fixture(scope="module")
def learned():
    takes = [take(i) for i in (1, 2, 3)]
    return takes, fit(takes, kind="iphone", refit_all=True)


@pytest.fixture(scope="module")
def two_sessions():
    takes = [take(1, 0), take(2, 60), take(3, 5000), take(4, 5060)]
    return takes, fit(takes, kind="iphone", refit_all=True)


def test_combination_is_learned_and_playback_matches_validation(tmp_path, learned):
    takes, model = learned
    info = model.report["channels"]["mouthPucker"]
    assert model.approved[PUCKER] and info["nonlinear"]
    assert info["direct"]["r"] > 0.95
    assert model.report["sessions"] is None and model.report["session49"] is None
    assert not model.approved[GAZE].any()
    assert not model.waves.weights[:, ~model.trained[WAVED]].any()

    unseen = take(9, n=80)
    expected = _check_waves(takes, unseen, model.center, model.scale)
    cols = model.waves.weights.any(axis=0)
    for m in (model, inference_only(model)):
        path = tmp_path / "waves.npz"
        m.save(path)
        with np.load(path, allow_pickle=False) as data:
            assert data["schema"].item() == WAVE_SCHEMA
        m = DirectMapper.load(path)
        actual = np.stack([m.predict(x) for x in unseen.x])
        use = cols & m.approved[WAVED]
        assert use[WAVED == PUCKER].all()
        np.testing.assert_allclose(actual[:, WAVED[use]], expected[:, use], atol=1e-5)
        profile = Profile(iphone_axes=False)
        result = MapperOverride(m).apply(Motion.rest(), unseen.x[0], profile)
        np.testing.assert_allclose(
            result.blend, np.where(m.approved, actual[0], 0)[BLEND], atol=1e-6
        )
    # A pose far outside the recordings stays in range.
    for value in (-500, 500):
        wild = model.predict(np.full(383, value, "f"))
        assert np.isfinite(wild).all() and wild.min() >= 0 and wild.max() <= 1


def test_two_recordings_and_existing_bundle_keep_the_previous_estimator():
    model = fit([take(1), take(2)], kind="iphone", refit_all=True)
    assert model.waves is None and model.interactions is None
    assert bundled_mapper.load().waves is None


def test_sessions_come_from_folder_time_then_file_time(tmp_path):
    def file(name):
        path = tmp_path / name / "mapper_training.npz"
        path.parent.mkdir()
        path.write_bytes(b"")
        return path

    first = _saved_at(file("GNMTracker-20000101-120000-000001"))
    second = _saved_at(file("GNMTracker-20000101-120119-000002"))
    assert second - first == 79
    renamed = file("renamed")
    os.utime(renamed, (first + 900, first + 900))
    assert _saved_at(renamed) - first == pytest.approx(900)
    invalid = file("GNMTracker-20009999-120119-000003")
    os.utime(invalid, (first, first))
    assert _saved_at(invalid) == pytest.approx(first)

    def groups(*times, n=200):
        return _sessions([take(i, t, n) for i, t in enumerate(times)])

    # Chained gaps belong together and the order of adding files is irrelevant.
    assert groups(5000, 0, 280, 560) == [[1, 2, 3], [0]]
    assert groups(0, 299) is None
    assert groups(0, 300) == [[0], [1]]
    assert groups(0, None) is None
    assert groups(0, 900, n=100) is None  # Too little remains without a session.


def test_selection_excludes_the_whole_session_and_reports_its_score(two_sessions):
    takes, model = two_sessions
    report = model.report
    assert report["split"] == "leave_one_recording_out"
    assert report["sessions"] == 2 and report["session49"]["r"] > 0.9
    assert report["channels"]["mouthPucker"]["nonlinear"]
    takes = takes.copy()
    takes[1] = replace(takes[1], gain=np.full_like(takes[1].y, 0.5))
    folds = _sessions(takes)
    assert folds == [[0, 1], [2, 3]]
    pred, available, _, curved = _held_out(takes, folds, True)
    center, scale, *_ = _regression(takes[2:])
    for i in (0, 1):
        np.testing.assert_allclose(
            curved[i * 800 : (i + 1) * 800],
            _check_waves(takes[2:], takes[i], center, scale),
            atol=1e-6,
        )
    before = curved[:800].copy(), pred[:800].copy()
    # A change to the neighbour in the same session must not reach the score.
    changed = [takes[0], replace(takes[1], y=1 - takes[1].y), *takes[2:]]
    pred, _, _, curved = _held_out(changed, folds, True)
    np.testing.assert_array_equal(before[0], curved[:800])
    np.testing.assert_array_equal(before[1], pred[:800])
    assert available[PUCKER]


def test_nonlinear_gain_limited_to_one_session_is_not_selected():
    # The same combination has the opposite sign in the other session.
    takes = [take(1, 0), take(2, 60), take(3, 120), take(4, 9000), take(5, 9060), take(6, 9120)]
    for i, t in enumerate(takes):
        sign = 1 if i < 3 else -1
        t.x[:, 5] = sign
        t.y[:, PUCKER] = 0.4 + 0.15 * t.x[:, 0] + sign * 0.2 * t.x[:, 0] * t.x[:, 1]
    model = fit(takes, kind="iphone", refit_all=True)
    assert "nonlinear" not in model.report["channels"]["mouthPucker"]
    alone = fit(takes[:3], kind="iphone", refit_all=True)
    assert alone.report["channels"]["mouthPucker"]["nonlinear"]


def test_select_needs_both_metrics_and_complete_labels():
    y = np.tile(np.linspace(0, 1, 200)[:, None], (1, 52))
    pred = y + 0.1 * np.sin(np.arange(200))[:, None]
    better = np.repeat(y[:, :1], len(WAVED), axis=1)
    available = np.ones(52, bool)
    assert _select_waves(y, pred, better, available)[WAVED].all()
    assert not _select_waves(y, pred, better, available)[FOCUS].any()
    # Perfect timing with a larger error, then a gap, then an untrained channel.
    better[:, 0] += 0.3
    better[0, 1] = np.nan
    y[0, WAVED[2]] = np.nan
    available[WAVED[3]] = False
    chosen = _select_waves(y, pred, better, available)
    assert not chosen[WAVED[:4]].any() and chosen[WAVED[4:]].all()


def test_reject_malformed_wave_files(tmp_path, learned):
    _, model = learned
    w = model.waves
    path = tmp_path / "bad.npz"
    untrained = w.weights.copy()
    untrained[:, np.flatnonzero(~model.trained[WAVED])[0]] = 0.1
    for broken in (
        replace(w, projection=w.projection[:-1]),
        replace(w, frequency=w.frequency[:, :-1]),
        replace(w, phase=w.phase[:-1]),
        replace(w, phase=np.full_like(w.phase, np.nan)),
        replace(w, weights=w.weights[:, :-1]),
        replace(w, weights=untrained),
    ):
        replace(model, waves=broken).save(path)
        with pytest.raises(ValueError):
            DirectMapper.load(path)
    model.save(path)
    with np.load(path, allow_pickle=False) as data:
        kept = {k: data[k] for k in data.files if k != "wave_phase"}
    np.savez(path, **kept)
    with pytest.raises(ValueError, match="非線形"):
        DirectMapper.load(path)


def test_dialog_names_the_estimator_and_the_session_score(tmp_path, monkeypatch, two_sessions):
    from PySide6.QtWidgets import QApplication, QWidget

    from src import app
    from src.mapper_ui import PERSONAL, MapperDialog

    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", list)
    monkeypatch.setattr(app, "Viewfinder", QWidget)
    w = app.Window(tmp_path)
    d = MapperDialog(w)
    d.modes.button(PERSONAL).click()
    takes, model = two_sessions
    d.show_model(model)
    rows = {d.table.item(i, 0).text(): d.table.item(i, 5).text() for i in range(52)}
    assert rows["mouthPucker"] == "採用（非線形）"
    assert "4件（撮影2回）" in d.summary.text() and "別の撮影での目安" in d.summary.text()
    d.show_model(fit(takes[:2], kind="iphone", refit_all=True))
    assert "撮影" not in d.summary.text()
    d.reject()
    w.close()
    qt.processEvents()
