"""Short expression and scheduling regressions. No camera or network."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src import pipeline, response
from src.calibration import Calibrator, Profile
from src.cheeks import EDGE_Q, EDGE_X, OUTER_X, PATCH_X, QUALITY
from src.outputs import INDEX, Motion
from src.pipeline import Pipeline
from src.resample import INITIAL_DELAY, MIN_SPACING, PERIOD, Output


def calibrated():
    neutral = [0.0] * 64
    neutral[INDEX["cheekPuff"]] = 1.2e-5
    return Profile(strength=100, neutral=neutral, expression_response=True)


def motion(**channels):
    m = Motion.rest()
    for k, v in channels.items():
        m.blend[INDEX[k]] = v
    return m


def pulse(level, other=None):
    m = motion(mouthPucker=0.68, mouthFunnel=0.015, mouthClose=0.085, jawOpen=0.12)
    m.cheeks = np.array([level, other if other is not None else level], dtype=float)
    m.blend[response.PUFF] = max(m.cheeks)
    return m


def test_bilateral_onset_needs_change_contact_and_a_confirming_frame():
    state = response.PressureFilter()
    profile = calibrated()

    def sample(m, i):
        return response.refine(m, profile, state, i / 60).blend[response.PUFF]

    assert sample(pulse(0), 0) == 0
    assert sample(pulse(1e-7), 1) < 0.01
    assert sample(pulse(0), 2) == 0
    assert sample(pulse(1e-7), 3) < 0.01
    assert sample(pulse(8e-8), 4) > 0.35
    assert sample(pulse(6e-8), 5) > 0.50
    speech = pulse(5e-8)
    speech.blend[INDEX["jawOpen"]] = 0.50
    assert sample(speech, 6) < 0.01
    assert sample(pulse(1e-7), 27) < 0.01
    for i in range(28, 48):
        assert sample(pulse(1e-7), i) < 0.01


@pytest.mark.parametrize(
    "veto", ["side", "smile", "kiss", "turn", "override", "gain", "gap"]
)
def test_no_brief_puff_on_unrelated_signals(veto):
    profile = calibrated()
    state = response.PressureFilter()
    response.refine(pulse(0), profile, state, 0)
    m = pulse(1e-7, 0 if veto == "side" else 1e-7)
    if veto == "smile":
        m.blend[response.SMILE] = 0.5
    elif veto == "kiss":
        m.blend[response.FUNNEL] = 0.26
    elif veto == "turn":
        m.pose[1] = 30
    elif veto == "override":
        profile.cheek_full = [3.5, 4]
    elif veto == "gain":
        profile.gains[response.PUFF] = 0
    elif veto == "gap":
        m.blend[response.OPEN] = 0.35
    for i in range(1, 7):
        out = response.refine(m, profile, state, i / 60)
        assert max(out.cheeks) < 0.01


def test_short_measured_contour_accelerates_on_confirmation_only():
    baseline = np.zeros((2, 10))
    baseline[:, [QUALITY, EDGE_Q]] = 1
    m = motion()
    m.cheeks = np.zeros(2)
    p = calibrated()
    p.cheek_neutral = baseline.tolist()
    p.cheek_full = [4, 4]

    def response_to_bulge(enabled):
        p.expression_response = enabled
        f = Calibrator(p)
        m.cheek_sample = baseline.copy()
        f.step(m, 0)
        m.cheek_sample[0, [PATCH_X, OUTER_X, EDGE_X]] = 3.4
        return np.array([f.step(m, i / 60)[0].cheeks for i in range(1, 6)])

    original = response_to_bulge(False)
    revised = response_to_bulge(True)
    assert revised[0, 0] == pytest.approx(original[0, 0])
    assert revised[3, 0] > original[3, 0] + 0.10
    assert not revised[:, 1].any()


def test_steep_pitch_requires_both_lids_and_downward_gaze():
    p = calibrated()
    m = motion(eyeLookDownLeft=0.45, eyeLookDownRight=0.45)
    m.pose[0] = 35
    assert not response.refine(m, p).blend[response.LIDS].any()
    m.blend[response.LIDS] = [0.24, 0.19]
    corrected = response.refine(m, p).blend[response.LIDS]
    assert 0.55 < corrected[1] < corrected[0] < 0.85
    m.blend[response.LIDS] = [1, 0]
    np.testing.assert_array_equal(response.refine(m, p).blend[response.LIDS], [1, 0])
    m.blend[response.LIDS] = [1, 1]
    np.testing.assert_array_equal(response.refine(m, p).blend[response.LIDS], [1, 1])


def test_contact_supports_only_a_measured_drop_and_keeps_corner_sign():
    p = calibrated()
    m = motion(mouthClose=0.15, jawOpen=0.18, mouthFrownLeft=0.044)
    m.corners = np.array([-0.044, 0.12])
    out = response.refine(m, p)
    assert 0.22 < out.blend[response.FROWN[0]] < 0.37
    assert out.blend[response.FROWN[1]] == 0
    assert out.corners[0] == -out.blend[response.FROWN[0]]
    assert out.corners[1] == 0.12
    m.blend[response.PUCKER] = 0.71
    assert response.refine(m, p).blend[response.FROWN[0]] == 0.044


def test_salvage_only_completed_recent_work_on_a_clear_pipeline(monkeypatch):
    monkeypatch.setattr("src.pipeline.time.perf_counter", lambda: 1.0)
    for age, has_prior, backlog, keep in (
        (0.089, True, False, True),
        (0.089, False, False, False),
        (0.089, True, True, False),
        (0.14, True, False, False),
    ):
        pipe = Pipeline(None, threading.Event(), 60, live=True)
        if backlog:
            pipe.frames.put((None, 0.99))
        obs = SimpleNamespace(prior={} if has_prior else None)
        pipe.ready.put((None, 1 - age, 1, 0, obs))
        pipe.ready.put((None, 0.97, 2, 0, obs))
        assert pipe.pull(pipe.ready)[2] == (1 if keep else 2)


@pytest.mark.parametrize("late_ms", [0, 5, 14, 17, 19, 22, 24])
def test_interpolator_recovers_one_late_midpoint_without_burst(late_ms):
    out = Output()
    sent = []
    out._send = lambda m, blended, tracked: sent.append(
        (m.blend[response.OPEN], blended)
    )
    try:
        start = 10.0
        for i in range(5):
            out.timeline.add(start + 2 * PERIOD * i, motion(jawOpen=i % 2))
        origin = start + INITIAL_DELAY
        out.deadline = origin
        times = []
        for i in range(9):
            now = max(out.not_before, out.deadline)
            if i == 1:
                now += late_ms / 1000
            assert out._tick(now) == 0
            assert out._tick(now) >= MIN_SPACING - 1e-10
            times.append(now)
        np.testing.assert_allclose(
            [v for v, _ in sent], [0, 0.5, 1, 0.5, 0, 0.5, 1, 0.5, 0]
        )
        assert sum(blended for _, blended in sent) == 4
        assert min(np.diff(times)) >= MIN_SPACING - 1e-10
        assert times[-1] == pytest.approx(origin + 8 * PERIOD)
    finally:
        out.close()


def test_long_stall_skips_backlog_and_reset_discards_pacing():
    out = Output()
    sent = []
    out._send = lambda m, blended, tracked: sent.append(m.blend[response.OPEN])
    try:
        out.timeline.add(1, motion())
        out.timeline.add(1 + 2 * PERIOD, motion(jawOpen=1))
        out.deadline = 1 + INITIAL_DELAY
        assert out._tick(out.deadline + 0.09) == 0
        assert sent == [1]
        out.reset()
        assert out.not_before == 0 and out.deadline is None
        assert out._tick(3) is None
    finally:
        out.close()


@pytest.mark.parametrize("old,accepted", [(0, True), (0, False), (-1, True), (2, True)])
def test_frame_worker_restores_only_its_own_priority(monkeypatch, old, accepted):
    api = Mock()
    api.GetCurrentThread.return_value = 0xFFFFFFFFFFFFFFFE
    api.GetThreadPriority.return_value = old
    api.SetThreadPriority.return_value = accepted
    monkeypatch.setattr(pipeline.sys, "platform", "win32")
    monkeypatch.setattr(pipeline.ct, "WinDLL", lambda dll: api, raising=False)
    # Synchronous calls on the main thread must leave the UI alone.
    with pipeline.frame_worker():
        pass
    api.GetCurrentThread.assert_not_called()
    monkeypatch.setattr(pipeline.threading, "main_thread", lambda: None)
    with pytest.raises(ValueError, match="worker failure"), pipeline.frame_worker():
        raise ValueError("worker failure")
    values = [call.args[1] for call in api.SetThreadPriority.call_args_list]
    expected = [1, 0] if accepted else [1]
    assert values == (expected if old == 0 else [])


def test_frame_worker_continues_when_scheduling_is_unavailable(monkeypatch):
    monkeypatch.setattr(pipeline.sys, "platform", "win32")
    monkeypatch.setattr(pipeline.threading, "main_thread", lambda: None)
    missing = Mock(side_effect=OSError)
    monkeypatch.setattr(pipeline.ct, "WinDLL", missing, raising=False)
    with pipeline.frame_worker():
        missing.assert_called_once_with("kernel32")


@pytest.mark.parametrize("fps", [30, 60])
def test_confirmed_puff_can_dip_but_not_survive_a_release(fps):
    p = calibrated()
    state = response.PressureFilter()
    m = motion(mouthPucker=0.56, jawOpen=0.023)
    m.cheeks = np.zeros(2)

    def step(level, stamp):
        # Some capture adapters fill the same array on every observation.
        m.cheeks[:] = level
        return response.refine(m, p, state, stamp).blend[response.PUFF]

    assert step(0, 0) == 0
    for i in range(1, 4):
        high = step(1.15e-5, i / fps)
    assert high > 0.50
    m.blend[response.PUCKER] = 0.32
    assert step(2.6e-6, 4 / fps) > 0.48
    assert step((2.6e-6, 0), 5 / fps) < 0.01
    # The normal weak bilateral response remains, without a renewed boost.
    steady = step(2.6e-6, 6 / fps)
    assert state.onset is None
    assert 0 < steady <= response.refine(m, p).blend[response.PUFF] < 0.08
    assert step(0, 7 / fps) == 0


def test_unconfirmed_low_pressure_stays_low_and_missing_frame_resets_onset():
    p = calibrated()
    m = motion(mouthPucker=0.33, jawOpen=0.02)
    m.cheeks = np.full(2, 2.6e-6)
    state = response.PressureFilter()
    for i in range(16):
        assert response.refine(m, p, state, i / 60).blend[response.PUFF] < 0.08
    response.refine(pulse(0), p, state, 0.3)
    response.refine(pulse(1e-7), p, state, 0.32)
    assert state.onset is not None
    response.refine(Motion.rest(), p, state, None)
    assert state.previous is None and state.onset is None
    assert response.refine(pulse(1e-7), p, state, 0.36).blend[response.PUFF] < 0.01


@pytest.mark.parametrize("pitch,travel", [(39, 0.09), (-43, 0.31)])
def test_extreme_pitch_requires_bilateral_closure_and_downward_gaze(pitch, travel):
    m = motion(eyeBlinkLeft=travel, eyeBlinkRight=travel)
    m.pose[0] = pitch
    p = calibrated()
    assert np.allclose(response.refine(m, p).blend[response.LIDS], travel)
    m.blend[list(response.DOWN)] = 0.7
    assert min(response.refine(m, p).blend[response.LIDS]) > travel + 0.22
    p.closed = [0.82, 0.81]
    assert np.allclose(response.refine(m, p).blend[response.LIDS], travel)
    p.closed = None
    m.blend[response.LIDS] = (0.88, 0)
    assert np.allclose(response.refine(m, p).blend[response.LIDS], (0.88, 0))
    m.blend[response.LIDS] = (0, 0)
    assert not response.refine(m, p).blend[response.LIDS].any()


def test_frown_preserves_travel_and_rejects_lip_compression():
    p = calibrated()
    m = motion(jawOpen=0.16, mouthClose=0.14)
    curve = []
    for v in np.linspace(0, 1, 501):
        m.blend[response.FROWN[1]] = v
        out = response.refine(m, p)
        curve.append(out.blend[response.FROWN[1]])
        assert out.blend[response.FROWN[0]] == 0
    assert curve[0] == 0 and curve[-1] == 1 and min(np.diff(curve)) >= 0
    m.blend[response.FROWN[1]] = 0.035
    m.blend[response.PRESS[1]] = 0.30
    plain = response.refine(m, p).blend[response.FROWN[1]]
    m.blend[response.DIMPLE[1]] = 0.42
    assert response.refine(m, p).blend[response.FROWN[1]] < plain * 0.5


@pytest.mark.parametrize(
    "delay,late,midpoint",
    [
        (0.055, 0.028, True),
        (0.055, 0.032, True),
        (0.055, 0.034, False),
        (0.082, 0.028, False),
        (0.082, 0.023, True),
    ],
)
def test_late_midpoint_only_when_one_tick_behind_and_within_budget(
    delay, late, midpoint
):
    output = Output()
    received = []
    output._send = lambda m, blended, tracked: received.append(m.blend[response.OPEN])
    try:
        for i in range(4):
            output.timeline.add(1 + i * 2 * PERIOD, motion(jawOpen=i / 3))
        output.playout.delay = delay
        output.deadline = 1 + delay + PERIOD
        now = output.deadline + late
        assert output._tick(now) == 0
        assert len(received) == 1
        assert (abs(received[0] - 1 / 6) < 1e-6) == midpoint
        assert output._tick(now) >= MIN_SPACING - 1e-10
    finally:
        output.close()
