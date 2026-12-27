"""Calibrated channel ranges and transient recovery, without camera or network."""

from dataclasses import replace

import numpy as np
import pytest

from src import response
from src.calibration import Calibrator, Profile
from src.outputs import INDEX, Motion
from src.resample import (
    INITIAL_DELAY,
    LATE_GRACE,
    MAX_DELAY,
    MIN_SPACING,
    PERIOD,
    SNAP,
    Output,
    Timeline,
)


def neutral():
    return Profile(neutral=[0.0] * 64, strength=100, smooth=0, expression_response=True)


def face(**channels):
    m = Motion.rest()
    for k, value in channels.items():
        m.blend[INDEX[k]] = value
    return m


def test_only_registered_faces_get_new_range_and_opt_out_preserves_input():
    m = face(browDownLeft=0.16, eyeWideRight=0.08, jawOpen=0.44)
    original = m.blend.copy()
    p = neutral()
    assert response.apply(m, replace(p, expression_response=False)) is m
    np.testing.assert_array_equal(response.refine(m, Profile()).blend, original)
    out = response.refine(m, p)
    assert out.blend[INDEX["browDownLeft"]] > 0.28
    assert out.blend[INDEX["eyeWideRight"]] > 0.12
    assert 0.25 < out.blend[response.OPEN] < 0.4
    np.testing.assert_array_equal(m.blend, original)
    np.testing.assert_array_equal(response.refine(Motion.rest(), p).blend, np.zeros(52))


@pytest.mark.parametrize(
    "key",
    ["eyeWide", "browDown", "eyeSquint", "cheekSquint", "mouthLowerDown"],
)
def test_single_side_remains_independent_after_mirroring_and_gain(key):
    left, right = INDEX[key + "Left"], INDEX[key + "Right"]
    p = neutral()
    p.iphone_axes = True
    m = face(jawOpen=0.49, eyeSquintLeft=0.36)
    m.blend[left] = 0.18
    f = Calibrator(response.native_profile(p))
    enabled = f.step(m, 0)[0]
    assert enabled.blend[right] > 0.18 and enabled.blend[left] == 0
    p.gains[right] = 0.5
    half = Calibrator(response.native_profile(p)).step(m, 0)[0].blend
    assert half[right] == pytest.approx(0.5 * enabled.blend[right])
    p.gains[right] = 0
    disabled = Calibrator(response.native_profile(p)).step(m, 0)[0].blend
    assert disabled[right] == disabled[left] == 0


def test_turns_downward_gaze_and_closure_do_not_boost_opening_or_squint():
    p = neutral()
    m = face(eyeWideLeft=0.09, eyeSquintRight=0.27, cheekSquintRight=0.19)
    m.pose[1] = -32
    np.testing.assert_array_equal(response.refine(m, p).blend, m.blend)
    m.pose[1] = 0
    m.blend[INDEX["eyeLookDownRight"]] = 0.57
    m.blend[INDEX["eyeBlinkLeft"]] = 1
    np.testing.assert_array_equal(response.refine(m, p).blend, m.blend)


def test_relaxed_lids_preserve_registered_span_wink_and_squeeze():
    m = face(eyeBlinkLeft=0.46, eyeBlinkRight=0.47)
    p = neutral()
    idx = response.LIDS
    assert np.all(response.refine(m, p).blend[idx] < response.refine(m, Profile()).blend[idx])
    for pair in ([1, 1], [1, 0], [0.05, 0.85]):
        m.blend[idx] = pair
        np.testing.assert_array_equal(
            response.refine(m, p).blend[idx], response.refine(m, Profile()).blend[idx]
        )
    m.blend[idx] = 0.55
    p.closed = [0.7, 0.75]
    np.testing.assert_array_equal(
        response.refine(m, p).blend[idx],
        response.refine(m, Profile(closed=p.closed)).blend[idx],
    )


@pytest.mark.parametrize("close", [0.0, 0.07, 0.33, 0.75, 1.0])
@pytest.mark.parametrize("pucker", [0.0, 0.68])
def test_lip_contact_never_changes_sign_or_inverts_jaw_travel(close, pucker):
    p = neutral()
    outputs = []
    for jaw in np.linspace(0, 1, 101):
        m = face(jawOpen=jaw, mouthClose=close, mouthPucker=pucker)
        b = response.refine(m, p).blend
        assert np.all((b >= 0) & (b <= 1))
        delta = b[response.OPEN] - b[response.CLOSE]
        if abs(jaw - close) < 1e-9:
            assert delta == pytest.approx(0)
        else:
            assert np.sign(delta) == np.sign(jaw - close)
        outputs.append(b[response.OPEN])
    assert outputs[0] == 0 and outputs[-1] == 1
    assert np.all(np.diff(outputs) > 0)


def test_protrusion_cannot_create_contact_or_lower_lip_movement():
    p = neutral()
    m = face(jawOpen=0.32, mouthPucker=0.5, mouthClose=0.22)
    rounded = response.refine(m, p).blend
    m.blend[response.PUCKER] = 0.0
    plain = response.refine(m, p).blend

    def opening(b):
        return b[response.OPEN] - b[response.CLOSE]

    assert 0 < opening(rounded) < opening(plain) < 0.1
    p.gains[response.CLOSE] = 0.0
    m.blend[response.PUCKER] = 0.5
    out = Calibrator(p).step(m, 0)[0]
    assert out.blend[response.CLOSE] == 0 and not out.blend[list(response.LOWER)].any()


@pytest.mark.parametrize("level", [0.1, 0.2, 0.35, 0.60, 0.85, 0.96])
def test_smooth_travel_through_lip_contact_and_asymmetric_lid_closure(level):
    p = neutral()
    m = face(mouthPucker=0.83, eyeBlinkRight=level)
    travel = []
    for v in np.linspace(0, 1, 201):
        m.blend[response.OPEN] = m.blend[response.LIDS[0]] = v
        m.blend[response.CLOSE] = level
        opened = response.refine(m, p).blend
        m.blend[response.OPEN] = level
        m.blend[response.CLOSE] = v
        closed = response.refine(m, p).blend
        travel.append(
            (
                max(0, opened[response.OPEN] - opened[response.CLOSE]),
                closed[response.CLOSE],
                opened[response.LIDS[0]],
            )
        )
    # No backward motion, including the transition from partial to full scale.
    steps = np.diff(travel, axis=0)
    assert np.min(steps) >= -1e-10
    assert np.max(steps) < 0.025


@pytest.mark.parametrize("key", ["eyeBlinkLeft", "cheekPuff", "mouthPucker", "jawOpen"])
@pytest.mark.parametrize("peak", [True, False])
def test_recover_only_last_supported_extremum_and_resume_cadence(key, peak):
    stream = Output()
    packets = []
    stream._send = lambda m, blend, valid: packets.append((m.blend[INDEX[key]], blend, valid))
    try:
        for i in range(7):
            stream.timeline.add(1 + i * 2 * PERIOD, face(**{key: float((i == 1) == peak)}))
        start = 1 + INITIAL_DELAY
        stream.deadline = start + PERIOD
        times = []
        for i in range(10):
            now = max(stream.deadline, stream.not_before) + (0.039 if i == 0 else 0)
            assert stream._tick(now) == 0
            assert stream._tick(now) >= MIN_SPACING - 1e-10
            times.append(now)
        assert packets[0] == (float(peak), False, True)
        assert packets[1] == pytest.approx((0.5, True, True))
        assert min(np.diff(times)) >= MIN_SPACING - 1e-10
        assert times[-1] == pytest.approx(start + 11 * PERIOD)
    finally:
        stream.close()


def test_recovery_rejects_noise_ramps_losses_and_stale_or_misaligned_measurements():
    track = Timeline()
    center = 2.0
    for a, b, c in ((0, 0.05, 0), (0.2, 0.5, 0.8), (0, 1, 0)):
        for i, v in enumerate((a, b, c)):
            track.add(center + (i - 1) * 2 * PERIOD, face(eyeBlinkRight=v))
        assert track.has_turn(center, center + 0.075) == (b == 1)
    assert not track.has_turn(center, center + MAX_DELAY + LATE_GRACE + 0.0001)
    assert not track.has_turn(center + SNAP + 0.0001, center + 0.075)
    track.add(center + 4 * PERIOD, Motion.rest(), False)
    assert not track.has_turn(center, center + 0.075)
    track.add(center + 6 * PERIOD, Motion.rest())
    assert not track.has_turn(center, center + 0.075)


@pytest.mark.parametrize("late,delay", [(0.041, 0.08), (0.075, 0.04)])
def test_never_replay_a_peak_outside_the_budget(late, delay):
    output = Output()
    packets = []
    output._send = lambda m, *_: packets.append(m.blend[response.OPEN])
    try:
        for i in range(4):
            output.timeline.add(1 + 2 * i * PERIOD, face(jawOpen=float(i == 1)))
        output.playout.delay = delay
        output.deadline = 1 + delay + PERIOD
        assert output._tick(output.deadline + late) == 0
        assert len(packets) == 1 and packets[0] < 0.99
    finally:
        output.close()
