"""Causal eye widening and lash stability in the calibrated expression path."""

from dataclasses import replace

import numpy as np
import pytest

from src import geometry, regional, response
from src.calibration import Calibrator, Profile
from src.outputs import Motion


def profile():
    return Profile(
        expression_response=True,
        strength=100,
        neutral=[0.0] * 64,
        geometry_neutral=[1.0] * geometry.COUNT,
    )


def sample(side, top, bottom=0.0, confidence=1.0):
    raw = np.ones(geometry.COUNT)
    lo, hi, _ = response.LID_SHAPE[side]
    raw[hi] += top
    raw[lo] += bottom
    return geometry.Sample(raw, np.full_like(raw, confidence))


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("mirror", [False, True])
def test_weak_lift_needs_local_support_without_changing_other_channels(side, mirror):
    p = replace(profile(), iphone_axes=mirror)
    m = Motion.rest()
    m.blend[list(regional.WIDE)] = 0.10
    m.blend[regional.OUTER[1 - side]] = 0.26
    m.blend[regional.UP[side]] = 0.1
    m.blend[regional.LID[1 - side]] = 0.04
    prior = response.apply(m, p)
    # An upward gaze can move both lids by nearly the same amount.
    new = response.apply(m, p, sample=sample(side, 0.63, 0.59))
    slot = regional.WIDE[side ^ mirror]
    assert 0 < new.blend[slot] < 0.30 * prior.blend[slot]
    keep = np.arange(52) != slot
    np.testing.assert_array_equal(new.blend[keep], prior.blend[keep])
    np.testing.assert_array_equal(new.pose, prior.pose)
    np.testing.assert_array_equal(m.blend[list(regional.WIDE)], [0.1, 0.1])


@pytest.mark.parametrize("hz", [24, 30, 60, 120])
@pytest.mark.parametrize("side", [0, 1])
def test_opening_and_wink_do_not_inherit_suppression(hz, side):
    p = profile()
    new, prior = Calibrator(p), Calibrator(replace(p, geometry_neutral=None))
    wide, blink = regional.WIDE[side], regional.LID[side]
    for i, (v, lift, closed) in enumerate([
        (0.0, 0, 0), (0.09, 0.07, 0), (0.02, 0.0, 0),
        (0.13, 0.62, 0), (0.78, 0.08, 0), (0.97, 0.90, 0),
        (0, -4.0, 1), (0, -3, 0.86), (0.21, 0.71, 0), (0, 0, 0),
    ]):
        m = Motion.rest()
        m.blend[wide], m.blend[blink] = v, closed
        a = prior.step(m, i / hz)[0].blend
        b = new.step(replace(m, geometry_sample=sample(side, lift)), i / hz)[0].blend
        np.testing.assert_array_equal(np.delete(a, wide), np.delete(b, wide))
        if i == 1:
            assert 0 < b[wide] < a[wide]
        if i in (3, 4, 5, 8):
            assert b[wide] == a[wide] > 0
        if i == 6:
            # The existing time-based smoothing can leave a small residual
            # even on a full closure. Require the original first-frame peak.
            assert b[blink] == a[blink] > 0.85


def test_unregistered_low_confidence_and_off_mode_pass_through():
    p = profile()
    m = Motion.rest()
    m.blend[regional.WIDE[0]] = 0.09
    for cfg, obs in (
        (p, sample(0, 0, confidence=0.23)),
        (replace(p, geometry_neutral=None), sample(0, 0)),
        (replace(p, geometry_neutral=None, neutral=None), sample(0, 0)),
        (replace(p, expression_response=False), sample(0, 0)),
    ):
        np.testing.assert_array_equal(
            response.apply(m, cfg, sample=obs).blend, response.apply(m, cfg).blend
        )


def test_steady_wide_is_monotone_and_preserves_gain_mute_and_rest():
    p = profile()
    obs = sample(0, 0.08)
    slot = regional.WIDE[0]
    vals = []
    for v in np.linspace(0, 1, 501):
        m = Motion.rest()
        m.blend[slot] = v
        regional.adjust(m, p, sample=obs)
        vals.append(m.blend[slot])
    assert vals[0] == 0 and vals[-1] == 1 and min(np.diff(vals)) > 0
    for gain in (0, 0.4, 1.8):
        m = Motion.rest()
        p.gains[slot] = gain
        m.blend[slot] = 0.20 * gain
        regional.adjust(m, p, sample=obs)
        assert m.blend[slot] == pytest.approx(vals[100] * gain)
    m = Motion.rest()
    m.blend[regional.OUTER[0]] = 0.6
    regional.adjust(m, p, sample=obs)
    assert m.blend[slot] == 0


@pytest.mark.parametrize("hz", [24, 30, 60, 120])
@pytest.mark.parametrize("side", [0, 1])
def test_sustained_small_lift_recovers_on_one_side_at_live_rates(side, hz):
    p = profile()
    s = response.PressureFilter()
    m = Motion.rest()
    m.blend[list(regional.WIDE)] = 0.10
    obs = sample(side, 0.16)
    key, other = regional.WIDE[side], regional.WIDE[1 - side]
    ref = response.apply(m, p, sample=obs).blend
    peak = response.apply(m, p).blend[key]
    trace = []
    for i in range(hz // 3 + 1):
        b = response.apply(m, p, pressure_filter=s, now=i / hz, sample=obs).blend
        assert b[other] == ref[other]
        trace.append(b[key])
    assert trace[0] == ref[key] > 0
    assert trace[round(hz / 6)] > 2.2 * ref[key]
    assert 0.7 * peak < trace[-1] <= peak
    assert min(np.diff(trace)) >= -1e-12
    # A real closure is never held back by a preceding weak lift.
    m.blend[key] = 0
    m.blend[regional.LID[side]] = 1
    out = response.apply(m, p, pressure_filter=s, now=(i + 1) / hz, sample=obs)
    assert out.blend[key] == 0 and out.blend[regional.LID[side]] == 1


@pytest.mark.parametrize("side", [0, 1])
def test_flicker_and_upward_translation_never_accumulate(side):
    p, s = profile(), response.PressureFilter()
    key = regional.WIDE[side]
    m = Motion.rest()
    m.blend[key] = 0.11
    for i in range(75):
        # A single-frame jump is interleaved with common lid translation.
        obs = sample(side, 0.20) if i % 2 else sample(side, 0.45, 0.42)
        out = response.apply(m, p, pressure_filter=s, now=i / 24, sample=obs)
        assert out.blend[key] == response.apply(m, p, sample=obs).blend[key]


@pytest.mark.parametrize("interruption", [
    "missing", "lost", "unreliable", "wink", "clock", "gap", "smooth_off", "neutral", "mute",
])
def test_lift_history_cannot_leak_across_interruption(interruption):
    p, s = profile(), response.PressureFilter()
    key = regional.WIDE[0]
    m = Motion.rest()
    m.blend[key] = 0.14
    obs = sample(0, 0.18)

    def step(t, frame=m, config=p, observation=obs):
        return response.apply(frame, config, pressure_filter=s, now=t, sample=observation).blend[key]

    floor = step(0)
    for i in range(1, 20):
        assert step(i / 60) >= floor
    assert step(20 / 60) > 4 * floor
    if interruption == "clock":
        assert step(0.1) == floor
        return
    if interruption == "gap":
        assert step(1.0) == floor
        return
    if interruption == "missing":
        step(0.35, observation=None)
    elif interruption == "lost":
        step(None)
    elif interruption == "unreliable":
        step(0.35, observation=sample(0, 0.18, confidence=0.22))
    elif interruption == "wink":
        wink = replace(m, blend=m.blend.copy())
        wink.blend[regional.LID[0]] = 0.8
        step(0.35, wink)
    elif interruption == "smooth_off":
        assert step(0.35, config=replace(p, smooth=0)) == floor
    elif interruption == "neutral":
        step(0.35, observation=sample(0, 0.0))
    elif interruption == "mute":
        mute = replace(p, gains=list(p.gains))
        mute.gains[key] = 0
        assert step(0.35, config=mute) == 0
    assert s.lid_lift[0] is None
    assert step(0.37) == pytest.approx(floor, abs=0.01)
