"""Regression coverage for smoothing after the direct Mapper replaces the standard lids."""

from types import SimpleNamespace

import numpy as np
import pytest

from src import geometry
from src.calibration import Profile
from src.cheeks import GAP, QUALITY, WIDTH
from src.direct_mapper import MapperEyelids, MapperOverride
from src.outputs import INDEX, NAMES, Motion
from src.regional import LID_SHAPE
from src.response import BLEND, native_profile


def mapper(*, bundled=False, trial=False):
    # Feed known raw predictions, including one unselected eye channel.
    mask = np.array([not name.startswith("eyeLook") for name in NAMES])
    mask[INDEX["eyeSquintRight"]] = False
    model = SimpleNamespace(
        approved=mask, trained=mask, predict=lambda x: None if x is None else x.copy()
    )
    return MapperOverride(model, trial, bundled=bundled)


@pytest.mark.parametrize("axes", [True, False])
@pytest.mark.parametrize("bundled", [True, False])
def test_only_selected_lids_are_smoothed_before_mirroring_and_gains(axes, bundled):
    selection = mapper(bundled=bundled)
    display = Profile(iphone_axes=axes)
    left = INDEX["eyeBlinkLeft"]
    side = left if axes else BLEND[left]
    display.gains[side] = 1.75
    profile = native_profile(display)
    state = MapperEyelids()
    base = Motion(np.linspace(0.2, 0.6, 52), np.arange(12, dtype=float))
    raw = base.blend.copy()
    x = np.full(52, 0.14)
    first = selection.apply(base, x, profile, eyelids=state, now=0)
    x[:] = 0.16
    out = selection.apply(base, x, profile, eyelids=state, now=1 / 60)
    unfiltered = selection.apply(base, x, profile)
    changed = [i for i, _a, _b in state.CHANNELS if selection.mask[i]]
    if not axes:
        changed = BLEND[changed]
    keep = np.ones(52, bool)
    keep[changed] = False
    np.testing.assert_array_equal(out.blend[keep], unfiltered.blend[keep])
    assert np.all(first.blend[changed] < out.blend[changed])
    assert np.all(out.blend[changed] < unfiltered.blend[changed])
    assert unfiltered.blend[side] == pytest.approx(0.28)
    assert out.pose is base.pose
    np.testing.assert_array_equal(base.blend, raw)
    display.gains[side] = 0
    muted = selection.apply(base, x, native_profile(display), eyelids=state, now=2 / 60)
    assert muted.blend[side] == 0


@pytest.mark.parametrize("rate", [24, 30, 60, 120])
def test_wink_peaks_release_and_wide_opening_do_not_wait_for_another_frame(rate):
    state = MapperEyelids()
    blink, other, wide = map(INDEX.get, ("eyeBlinkLeft", "eyeBlinkRight", "eyeWideLeft"))
    for j, value in enumerate((0.0, 0.31, 0.83, 0.87, 0.82, 0.45, 0.0, 0.0, 0.0)):
        x = np.zeros(52)
        x[blink] = value
        x[other] = 0.12 + 0.02 * (j % 2)
        x[wide] = 0.17 if j == 7 else 0
        state.update(x, j / rate, 100)
        assert x[blink] == value
        assert x[wide] == (0.17 if j == 7 else 0)
        if j:
            assert 0.12 < x[other] < 0.14


def test_weak_held_lifts_recover_by_elapsed_time_and_do_not_have_a_dead_zone():
    def trace(rate, smooth):
        state = MapperEyelids()
        state.update(np.zeros(52), 0, smooth)
        key = INDEX["eyeWideRight"]
        for j in range(1, rate // 3 + 1):
            x = np.zeros(52)
            x[key] = 0.02
            state.update(x, j / rate, smooth)
            yield x[key]

    end = []
    for hz in (24, 30, 60, 120):
        samples = list(trace(hz, 38))
        assert 0 < samples[0] < 0.012 and min(np.diff(samples)) > 0
        assert 0.019 < samples[-1] < 0.02
        assert samples[0] > next(trace(hz, 80))
        end.append(samples[-1])
    assert np.ptp(end) < 1e-8


def test_trial_missing_disabled_and_discontinuous_frames_do_not_reuse_history():
    selection, trial = mapper(), mapper(trial=True)
    profile = Profile(iphone_axes=True)
    state = MapperEyelids()
    base = Motion.rest()
    key = INDEX["eyeSquintLeft"]

    def apply(t, v, chosen=selection):
        x = None if v is None else np.full(52, v)
        out = chosen.apply(base, x, profile, eyelids=state, now=t)
        return out.blend[key]

    assert apply(0, 0.12) == 0.12
    assert 0.12 < apply(0.02, 0.14) < 0.14
    assert apply(0.03, None) == 0
    assert apply(0.04, 0.14) == 0.14
    assert apply(0.05, 0.13, trial) == 0.13
    assert apply(0.06, 0.15) == 0.15
    profile.smooth = 0
    assert apply(0.07, 0.14) == 0.14
    profile.smooth = 38
    assert apply(0.08, 0.13) == 0.13
    assert apply(0.30, 0.11) == 0.11
    assert apply(0.30, 0.13) == 0.13
    assert apply(0.02, 0.14) == 0.14
    state.reset()
    assert apply(0.04, 0.12) == 0.12


def bite(height):
    m = Motion.rest()
    m.position_sample = np.array([0, height, height, 0, 1, 1, height], dtype=float)
    m.cheek_sample = np.zeros((2, 10))
    m.cheek_sample[:, QUALITY] = 1
    m.cheek_sample[:, WIDTH] = -4
    raw = np.zeros(geometry.COUNT)
    for lo, hi, _ in LID_SHAPE:
        raw[hi] = 8
    m.geometry_sample = geometry.Sample(raw, np.ones_like(raw))
    return m


@pytest.mark.parametrize("hz", [24, 30, 60, 120])
@pytest.mark.parametrize("axes", [True, False])
def test_chewing_relieves_only_open_lids_and_preserves_blink_filter_history(hz, axes):
    selection = mapper(bundled=True)
    p = Profile(iphone_axes=axes, geometry_neutral=bite(0).geometry_sample.raw.tolist())
    current, control = MapperEyelids(), MapperEyelids()
    prediction = np.full(52, 0.26)
    left = INDEX["eyeBlinkLeft"]
    right = INDEX["eyeBlinkRight"]
    measured, other = (right, left) if axes else (left, right)
    base = Motion.rest()

    def run(i, sample):
        kw = {"now": i / hz}
        old = selection.apply(base, prediction, p, eyelids=control, **kw)
        new = selection.apply(base, prediction, p, eyelids=current, measurement=sample, **kw)
        np.testing.assert_array_equal(current.previous, control.previous)
        np.testing.assert_array_equal(
            np.delete(new.blend, [left, right]), np.delete(old.blend, [left, right])
        )
        return old.blend, new.blend

    for j in range(hz):
        old, new = run(j, bite(3 * np.sin(4 * np.pi * j / hz)))
        if j / hz < 0.3:
            np.testing.assert_array_equal(old, new)
    assert 0 < new[measured] < 0.4 * old[measured]
    # A physical wink, a narrowed lid gap and low confidence each protect
    # only the corresponding side, independent of output mirroring.
    for i, cue in enumerate(("blink", "squint", "gap", "confidence")):
        m = bite(0)
        hi = LID_SHAPE[0][1]
        if cue == "blink":
            m.blend[left] = 0.25
        elif cue == "squint":
            m.blend[INDEX["eyeSquintLeft"]] = 0.5
        elif cue == "gap":
            m.geometry_sample.raw[hi] = 3.5
        else:
            m.geometry_sample.confidence[hi] = 0.2
        old, new = run(hz + i, m)
        assert new[measured] == old[measured] and new[other] < old[other]
    for j, v in enumerate((0.64, 0.95, 0.97, 0.80, 0.51, 0.0)):
        prediction[[left, right]] = v
        old, new = run(hz + 4 + j, bite(0))
        np.testing.assert_array_equal(new, old)
    prediction[:] = 0.25
    old, new = run(hz + 10, None)
    np.testing.assert_array_equal(old, new)
    assert current.chew.weight == 0


@pytest.mark.parametrize("mode", ["hold", "lips", "speech", "smile", "lost", "brief", "gaps"])
def test_chewing_correction_needs_verified_shared_motion(mode):
    state = MapperEyelids()
    for i in range(90):
        m = bite(3 * np.sin(4 * np.pi * i / 60) if mode != "hold" else 0)
        if mode == "lips":
            m.position_sample[6] = 0
        elif mode == "speech" or (mode == "brief" and i % 16 == 0):
            m.cheek_sample[:, GAP] = 4
        elif mode == "smile":
            m.blend[INDEX["mouthSmileRight"]] = 0.66
        elif mode == "lost":
            m.position_sample[4] = 0.1
        stamp = i / 60 + (i // 12 * 0.2 if mode == "gaps" else 0)
        x = np.full(52, 0.26)
        state.update(x, stamp, 38, measurement=m)
        np.testing.assert_array_equal(x, np.full(52, 0.26))
