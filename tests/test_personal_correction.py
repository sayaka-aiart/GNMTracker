"""The cheek and mouth correction on top of a personal Mapper, and nothing else."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from src import bundled_mapper, face_delta, gnm_mcp
from src.calibration import Profile
from src.direct_mapper import MapperEyelids, MapperHold, MapperOverride
from src.mapper_train import Take, fit
from src.mapper_ui import (
    BUNDLED,
    PERSONAL,
    PERSONAL_DELTA,
    MapperDialog,
    startup_mapper,
)
from src.outputs import INDEX, Motion
from src.response import BLEND

C = face_delta.CHANNELS
PUFF = INDEX["cheekPuff"]


def scene():
    rng = np.random.default_rng(77)
    points = rng.normal(320, 36, (729, 2)).astype(np.float32)
    points[175], points[546] = [430, 235], [210, 242]
    standard = Motion(
        np.linspace(0.05, 0.4, 52),
        np.zeros(12),
        cheeks=np.array([0.3, 0.15]),
        corners=np.zeros(2),
        mouth_position=np.zeros(3),
    )
    standard.blend[PUFF] = 0.3
    detection = SimpleNamespace(
        points=points,
        landmark_ids=face_delta.load()["landmark_ids"],
        landmark_sigma=np.full(729, 0.009, np.float32),
        landmark_visible=np.ones(729, bool),
        hybrid=True,
        motion=SimpleNamespace(pose=np.array([3.0, 5.0, -2.0, 0.0, 0.0, 0.0])),
        xr=rng.uniform(0, 0.4, 68).astype(np.float32),
    )
    return standard, detection, rng.normal(0, 0.4, 383).astype(np.float32)


def personal(approved=()):
    """Distinct, constant values: a mix-up with the bundled prediction is visible."""
    mask = np.zeros(52, bool)
    mask[[INDEX["jawOpen"], INDEX["eyeSquintLeft"], *approved]] = True
    y = np.full(52, 0.77, np.float32)
    return SimpleNamespace(
        approved=mask, trained=mask, predict=lambda x: y.copy() if x is not None else None
    )


@pytest.mark.parametrize("phone", [True, False])
@pytest.mark.parametrize("approved", [(), tuple(C)])
def test_seven_channels_match_the_bundled_correction(phone, approved):
    standard, detection, x = scene()
    profile = Profile(iphone_axes=phone)
    options = {"hybrid": True, "detection": detection}
    channels = C if phone else BLEND[C]
    reference = MapperOverride(bundled_mapper.load(), bundled=True).apply(standard, x, profile, **options)
    model = personal(approved)
    out = MapperOverride(model).apply(standard, x, profile, **options)
    plain = MapperOverride(model, teacher=False).apply(standard, x, profile, **options)

    np.testing.assert_allclose(out.blend[channels], reference.blend[channels], atol=1e-6)
    np.testing.assert_array_equal(np.delete(out.blend, channels), np.delete(plain.blend, channels))
    assert abs(out.blend[channels] - plain.blend[channels]).max() > 0.05
    # Each cheek and the signed VTS inputs follow, even if the fit rejected them.
    np.testing.assert_allclose(out.cheeks, out.blend[PUFF] * np.array([1, 0.5]), atol=1e-6)
    np.testing.assert_allclose(out.corners, reference.corners, atol=1e-6)
    assert out.mouth_position[0] == pytest.approx(reference.mouth_position[0], abs=1e-6)


def test_personal_accepted_values_return_without_a_usable_correction():
    standard, detection, x = scene()
    profile = Profile(iphone_axes=True)
    model = personal([PUFF])
    plain = MapperOverride(model, teacher=False).apply(standard, x, profile, hybrid=True, detection=detection)
    assert plain.blend[PUFF] == pytest.approx(0.77)
    detection.motion.pose[0] = 50
    for override, options in (
        (MapperOverride(model), {"hybrid": True, "detection": detection}),  # face turned away
        (MapperOverride(model), {"hybrid": True}),  # registration in progress
        (MapperOverride(model), {"hybrid": False, "detection": detection}),
        (MapperOverride(model, True), {"hybrid": True, "detection": scene()[1]}),
    ):
        out = override.apply(standard, x, profile, **options)
        np.testing.assert_array_equal(out.blend, plain.blend)
        np.testing.assert_array_equal(out.corners, standard.corners)


@pytest.mark.parametrize("approved", [(), tuple(C)])
@pytest.mark.parametrize("phone", [True, False])
def test_turning_away_hands_over_without_a_jump(phone, approved):
    standard, detection, x = scene()
    gain = 0.5
    profile = Profile(iphone_axes=phone, strength=55)
    if not phone:
        standard.blend = standard.blend[BLEND]
    standard.blend = standard.blend * gain
    standard.cheeks = standard.cheeks * gain
    override = MapperOverride(personal(approved))
    channels = C if phone else BLEND[C]
    plain = override.apply(standard, x, profile, hybrid=True).blend[channels]
    values = []
    for pitch in np.arange(27.0, 39.0, 0.25):
        detection.motion.pose[0] = pitch
        values.append(override.apply(standard, x, profile, hybrid=True, detection=detection).blend[channels])
    values = np.array(values)
    np.testing.assert_allclose(values[-1], plain, atol=1e-6)
    # Trust falls by 2.5% per step, across a handover of up to half the range.
    assert abs(values[0] - plain).max() > 0.1
    assert abs(np.diff(values, axis=0)).max() < 0.03


def test_personal_never_receives_the_bundled_blink_and_lip_recovery(monkeypatch):
    standard, detection, x = scene()
    state = MapperEyelids()

    def unexpected(*args, **kwargs):
        raise AssertionError("bundled-only recovery")

    monkeypatch.setattr(state.recovery, "apply", unexpected)
    monkeypatch.setattr(state.contact, "apply", unexpected)
    profile = Profile(geometry_neutral=np.zeros(83))
    options = {"hybrid": True, "detection": detection, "measurement": standard, "eyelids": state}
    selection = MapperOverride(personal())
    assert selection.delta and not selection.teacher
    for i in range(3):
        selection.apply(standard, x, profile, now=i / 60, **options)


def test_lost_face_releases_rejected_channels_too():
    standard, detection, x = scene()
    hold = MapperHold()
    out = MapperOverride(personal()).apply(
        standard, x, Profile(iphone_axes=True), hybrid=True, detection=detection, now=0.0, hold=hold
    )
    rest = Motion.rest()
    rest.mouth_position = np.zeros(3)
    fading = hold.release(rest, 0.2)
    active = C[out.blend[C] > 0.02]
    assert len(active) and (fading.blend[active] > 0).all()
    assert (fading.blend[active] <= out.blend[active]).all()


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(5)
    takes = []
    for seed in range(2):
        x = np.zeros((500, 383), "f")
        x[:, :2] = rng.uniform(-1, 1, (500, 2))
        y = np.zeros((500, 52), "f")
        y[:, INDEX["jawOpen"]] = 0.1 + np.maximum(x[:, 0], 0) * 0.8
        takes.append(Take(f"{seed:064d}", x, y, np.zeros((500, 52), "f"), np.arange(500) * 16.7))
    return fit(takes, kind="iphone")


@pytest.fixture
def window(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QWidget

    from src import app

    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", list)
    monkeypatch.setattr(app, "Viewfinder", QWidget)
    windows = []

    def launch():
        windows.append(app.Window(tmp_path))
        return windows[-1]

    yield launch
    for w in windows:
        w.close()
    qt.processEvents()


def choose(w, model, *, correction, remember=True):
    d = MapperDialog(w)
    d.modes.button(PERSONAL).click()
    d.show_model(model)
    d.mouth.setChecked(correction)
    d.remember.setChecked(remember)
    d.use.click()
    w.set_mapper(d.selection)
    w.save()


def test_switch_is_on_by_default_and_saved_apart_from_the_bundled_one(window, model):
    w = window()
    d = MapperDialog(w)
    assert d.modes.checkedId() == BUNDLED and d.mouth.isHidden() and not d.teacher.isHidden()
    d.modes.button(PERSONAL).click()
    assert not d.mouth.isHidden() and d.teacher.isHidden()
    assert d.mouth.isChecked() and not d.mouth.isEnabled()
    d.show_model(model)
    assert d.mouth.isEnabled()
    d.trial.setChecked(True)
    assert not d.mouth.isEnabled()
    d.reject()

    # A Mapper saved by an earlier version gains the correction.
    choose(w, model, correction=True)
    cfg = json.loads(w.prefs.read_text("utf8"))
    del cfg[PERSONAL_DELTA]
    assert startup_mapper(w.prefs.parent, cfg).delta

    choose(w, model, correction=False, remember=False)
    assert not w.mapper_override.delta and w.cfg[PERSONAL_DELTA] is True
    choose(w, model, correction=False)
    w = window()
    assert not w.mapper_override.bundled and not w.mapper_override.delta
    assert w.cfg["hybrid_teacher"] is True
    d = MapperDialog(w)
    assert d.modes.checkedId() == PERSONAL and not d.mouth.isChecked()
    d.modes.button(BUNDLED).click()
    assert d.teacher.isChecked()
    d.reject()


def test_damaged_correction_can_be_switched_off(window, model, tmp_path, monkeypatch):
    w = window()
    d = MapperDialog(w)
    d.modes.button(PERSONAL).click()
    d.show_model(model)
    broken = tmp_path / "broken.npz"
    broken.write_bytes(b"damaged")
    monkeypatch.setattr(bundled_mapper, "DELTA_PATH", broken)
    face_delta.load.cache_clear()
    try:
        d.use.click()
        assert "補正をオフ" in d.status.text() and d.selection.bundled
        d.mouth.setChecked(False)
        d.use.click()
        assert not d.selection.bundled and not d.selection.delta
    finally:
        monkeypatch.undo()
        face_delta.load.cache_clear()


def test_control_api_reports_and_switches_it(window, model):
    w = window()
    w.personal_mapper = model
    assert "personal" in gnm_mcp.OPERATIONS["set_mapper"]["description"]
    for given, expected in (({}, True), ({"hybrid_correction": False}, False), ({"hybrid_correction": True}, True)):
        w.control.change("set_mapper", {"mode": "personal", **given})
        status = w.control.status()
        assert status["mapper"] == "personal" and status["hybrid_correction"] is expected
        w.profile.geometry_neutral = [0.0] * 83
        assert w.control.status()["lip_contact_enabled"] is False
    w.cfg[PERSONAL_DELTA] = False
    w.control.change("set_mapper", {"mode": "personal"})
    assert not w.control.status()["hybrid_correction"]
