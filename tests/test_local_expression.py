"""Lower-lid, cheek pressure and tracking latency regressions. No physical devices."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src import geometry, response
from src.calibration import Calibrator, Profile
from src.detail import landmark_median
from src.outputs import INDEX, Motion
from src.resample import (
    INITIAL_DELAY,
    LATE_GRACE,
    MAX_DELAY,
    MIDPOINT_GRACE,
    MIN_SPACING,
    PERIOD,
    Output,
)


def profile():
    ref = [0.0] * 64
    ref[response.PUFF] = 1e-5
    return Profile(
        neutral=ref, strength=100, expression_response=True,
        geometry_neutral=[0.0] * geometry.COUNT,
    )


def motion(**channels):
    m = Motion.rest()
    for name, value in channels.items():
        m.blend[INDEX[name]] = value
    return m


def lids(rise, upper, cheek, quality=1.0, side=0):
    raw = np.zeros(geometry.COUNT)
    raw[list(response.LID_SHAPE[side])] = (rise, upper, cheek)
    return geometry.Sample(raw, np.full(geometry.COUNT, quality))


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("mirror", [True, False])
def test_lid_evidence_is_local_calibrated_and_independent_of_slider(side, mirror):
    p = profile()
    p.iphone_axes = mirror
    m = motion(eyeSquintLeft=0.07, eyeSquintRight=0.07)
    m.geometry_sample = lids(1.4, -0.1, 1.6, side=side)
    p.geometry_gains = [0.0] * geometry.COUNT
    b = Calibrator(response.native_profile(p)).step(m, 0)[0].blend
    high, low = response.EYE_SQUINT[side ^ mirror], response.EYE_SQUINT[1 - (side ^ mirror)]
    assert b[high] > b[low] + 0.04 > 0.11
    np.testing.assert_array_equal(b[response.LIDS], [0, 0])
    assert not b[response.PUFF]
    p.gains[high] = 0
    other = Calibrator(response.native_profile(p)).step(m, 0)[0].blend
    assert other[high] == 0 and other[low] == b[low]


@pytest.mark.parametrize(
    "values", [(0, -1.6, 1.4, 1), (1.4, 1.4, 1.8, 1), (1.5, 0, 0.1, 1), (2, -1, 2, 0.2)]
)
def test_blink_gaze_or_unreliable_geometry_cannot_supply_squint(values):
    p = profile()
    m = motion(eyeSquintLeft=0.06)
    np.testing.assert_array_equal(
        response.refine(m, p, sample=lids(*values)).blend, response.refine(m, p).blend
    )
    p.geometry_neutral = None
    np.testing.assert_array_equal(
        response.refine(m, p, sample=lids(2, -1, 2)).blend, response.refine(m, p).blend
    )
    p.geometry_neutral = list(lids(2, -1, 2).raw)
    np.testing.assert_array_equal(
        response.refine(m, p, sample=lids(2, -1, 2)).blend, response.refine(m, p).blend
    )


def test_paired_downward_gaze_releases_false_squint_and_preserves_real_closure():
    p = profile()
    m = motion(eyeSquintLeft=0.11, eyeLookDownLeft=0.62, eyeLookDownRight=0.57)
    m.blend[response.LIDS] = 1.0
    plain = response.refine(m, p)
    supported = response.refine(m, p, sample=lids(1.6, -0.5, 1.8))
    sq = response.EYE_SQUINT[0]
    assert 0 < plain.blend[sq] < supported.blend[sq] == pytest.approx(0.11)
    np.testing.assert_array_equal(plain.blend[response.LIDS], [1, 1])
    m.blend[sq] = 0
    assert response.refine(m, p, sample=lids(2, 0, 2)).blend[sq] == 0


def test_blink_suppresses_only_unsupported_tension_and_keeps_wink():
    p = profile()
    sq = response.EYE_SQUINT[0]
    m = motion(eyeSquintLeft=0.29, eyeBlinkLeft=1.0, eyeBlinkRight=1.0)
    relaxed = response.refine(m, p)
    squeeze = response.refine(m, p, sample=lids(1.5, -0.1, 1.5))
    assert relaxed.blend[sq] < 0.30 < squeeze.blend[sq]
    np.testing.assert_array_equal(squeeze.blend[response.LIDS], [1, 1])
    m.blend[response.LIDS[1]] = 0
    wink = response.refine(m, p)
    assert wink.blend[sq] > relaxed.blend[sq]
    assert wink.blend[response.EYE_SQUINT[1]] == 0


@pytest.mark.parametrize("support", [None, lids(1.6, -0.2, 1.6)])
def test_expression_ramp_remains_monotone(support):
    p = profile()
    sq = response.EYE_SQUINT[0]
    values = [
        response.refine(motion(eyeSquintLeft=v), p, sample=support).blend[sq]
        for v in np.linspace(0, 1, 101)
    ]
    assert values[0] == 0 and values[-1] == 1
    assert np.min(np.diff(values)) >= 0


def cheeks(level, other=None, lip=0.61):
    m = motion(mouthPucker=lip, jawOpen=0.044, mouthClose=0.029)
    m.cheeks = np.array([level, level if other is None else other])
    m.blend[response.PUFF] = max(m.cheeks)
    return m


@pytest.mark.parametrize("side", [0, 1])
def test_bulge_on_a_turn_needs_no_discount_if_contour_or_span_is_known(side):
    p = profile()
    m = cheeks(0.008, 0.008, 0.04)
    m.cheeks[side] = m.blend[response.PUFF] = 0.36
    m.chewing = np.array([0.30, 0.25, -0.17])
    assert response.refine(m, p).blend[response.PUFF] == 0.36
    m.pose[1] = 20
    weak = response.refine(m, p)
    assert 0.10 < weak.cheeks[side] < 0.18
    assert weak.cheeks[1 - side] == 0.008 and weak.blend[response.PUFF] == weak.cheeks[side]
    assert weak.chewing[side] < m.chewing[side] and weak.chewing[2] == -0.17
    np.testing.assert_array_equal(m.chewing, [0.3, 0.25, -0.17])
    contour = np.zeros(2)
    contour[side] = 0.85
    np.testing.assert_array_equal(response.refine(m, p, contour=contour).cheeks, m.cheeks)
    p.cheek_full = [4.5, 4.5]
    np.testing.assert_array_equal(response.refine(m, p).cheeks, m.cheeks)


def test_soft_puff_requires_two_active_sides_and_contact():
    p = profile()
    m = cheeks(2.3e-6, 2.4e-6)
    assert 0.35 < response.refine(m, p).blend[response.PUFF] < 0.56
    assert response.refine(cheeks(2.4e-6, 0), p).blend[response.PUFF] < 0.001
    assert response.refine(cheeks(2e-7), p).blend[response.PUFF] < 0.001
    for key in ("mouthFunnel", "mouthSmileLeft", "jawOpen", "mouthLeft"):
        veto = cheeks(2.4e-6)
        veto.blend[INDEX[key]] = 0.46
        assert response.refine(veto, p).blend[response.PUFF] < 0.001


@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("end", ["zero", "side", "open", "lost", "time", "smile", "registered"])
def test_only_confirmed_bilateral_pressure_survives_relaxing_lips(fps, end):
    p = profile()
    state = response.PressureFilter()

    def step(m, i):
        return response.refine(m, p, state, i / fps).blend[response.PUFF]

    for i in range(6):
        step(cheeks(5e-5), i)
    relaxed = cheeks(2.6e-6, lip=0.33)
    assert step(relaxed, 6) > 0.32
    assert response.refine(relaxed, p).blend[response.PUFF] < 0.1
    if end == "zero":
        relaxed = cheeks(0.0)
    elif end == "side":
        relaxed = cheeks(2.6e-6, 0, 0.33)
    elif end == "open":
        relaxed.blend[response.OPEN] = 0.65
    elif end == "lost":
        response.refine(Motion.rest(), p, state, None)
    elif end == "time":
        for i in range(7, 7 + fps):
            step(relaxed, i)
    elif end == "smile":
        relaxed.blend[response.SMILE] = 0.50
    elif end == "registered":
        p.cheek_full = [3.0, 3.0]
    assert step(relaxed, 7 + fps if end == "time" else 7) < 0.1


def test_real_deflation_is_not_held_by_weak_continuation():
    p, state = profile(), response.PressureFilter()
    for i in range(8):
        response.refine(cheeks(4e-4), p, state, i / 60)
    for i in range(8, 12):
        m = cheeks(4e-4 * 0.60 ** (i - 7), lip=0.45)
        result = response.refine(m, p, state, i / 60)
    assert result.blend[response.PUFF] < 0.35


@pytest.mark.parametrize("length", [5, 7, 8, 9, 11])
def test_packed_landmarks_match_numpy_for_strided_floats_and_invalid_values(length):
    x = np.random.default_rng(211).normal(size=(17, length, 3)).astype(np.float32)
    x[0, 0, 0] = np.nan
    x[1, -1, 0] = np.inf
    rows = x.transpose(0, 2, 1)
    np.testing.assert_array_equal(landmark_median(rows), np.median(rows, axis=-1))


def test_warmup_cannot_advance_real_tracking_or_run_after_stop():
    from src.tracker import GMR_SIGNATURE, Tracker

    t = SimpleNamespace(adaptive=True, glr=Mock(), gmr=Mock(), detector=Mock())
    stop = threading.Event()
    Tracker.prime(t, stop)
    t.glr.backend.prime.assert_called_once_with(t.glr.signature)
    t.gmr.backend.prime.assert_called_once_with(GMR_SIGNATURE)
    assert not t.detector.detect.call_args.args[0].any()
    stop.set()
    Tracker.prime(t, stop)
    assert t.glr.backend.prime.call_count == t.gmr.backend.prime.call_count == 1


def test_prime_only_runs_once_and_has_invertible_camera():
    from src.streaming import ReplayBackend

    spec = SimpleNamespace(shape=(1, 3, 3), dtype=np.float32)
    engine = SimpleNamespace(inputs={"camera_to_image": spec})
    launched = []

    class Fake(ReplayBackend):
        def __call__(self, inputs, *, signature):
            self.runners[signature] = engine
            launched.append(inputs)

    backend = Fake({"gmr": engine})
    backend.prime("gmr")
    backend.prime("gmr")
    assert len(launched) == 1 and np.linalg.det(launched[0]["camera_to_image"][0]) > 0


def test_planned_midpoint_wait_is_bounded_and_uses_new_measurement():
    out = Output()
    out.interpolate = True
    out.playout.paired = True
    sent = []
    out._send = lambda m, blend, ok: sent.append((m.blend[0], blend))
    try:
        out.timeline.add(1, motion())
        out.deadline = 1 + PERIOD + INITIAL_DELAY
        now = out.deadline + MIDPOINT_GRACE + 0.002
        out.expect_fit(1 + 2 * PERIOD, now - 0.003)
        assert 0 < out._tick(now) <= 0.0005 and not sent
        next_frame = motion()
        next_frame.blend[0] = 1.0
        out.timeline.add(1 + 2 * PERIOD, next_frame)
        assert out._tick(now + 0.003) == 0
        assert sent == [(pytest.approx(0.5), True)]
        assert out._tick(now + 0.003) >= MIN_SPACING - 1e-9
        out.reset()
        assert out.fitting is None
    finally:
        out.close()


def test_deferred_midpoint_that_times_out_holds_once_without_skipping():
    out = Output()
    out.interpolate = out.playout.paired = True
    out._send = Mock()
    try:
        first = motion()
        out.timeline.add(1, first)
        initial = out.deadline = 1 + PERIOD + INITIAL_DELAY
        out.expect_fit(1 + 2 * PERIOD, initial + 0.012)
        now = initial + MIDPOINT_GRACE + 0.0001
        assert 0 < out._tick(now) <= 0.0005
        expired = initial + MIDPOINT_GRACE + PERIOD / 2 + 0.0001
        assert out._tick(expired) == 0
        out._send.assert_called_once_with(first, False, True)
        assert out.deadline == pytest.approx(initial + PERIOD)
        assert out.deferred is None
        assert out._tick(expired) >= MIN_SPACING - 1e-9
    finally:
        out.close()


@pytest.mark.parametrize("case", ["stale", "future", "loss", "cap", "missing", "unpaired"])
def test_no_wait_without_recent_ordered_fit_or_budget(case):
    out = Output()
    out.interpolate = True
    out.playout.paired = case != "unpaired"
    out._send = Mock()
    try:
        out.timeline.add(1, motion(), case != "loss")
        if case == "cap":
            out.playout.delay = MAX_DELAY
        out.deadline = 1 + PERIOD + out.playout.delay
        now = out.deadline + MIDPOINT_GRACE + 0.0001
        if case != "missing":
            out.expect_fit(1.15 if case == "future" else 1 + 2 * PERIOD,
                           now - (0.020 if case == "stale" else 0.003))
        assert out._tick(now) == 0
        out._send.assert_called_once()
        assert out.deadline - now < PERIOD + LATE_GRACE
    finally:
        out.close()
