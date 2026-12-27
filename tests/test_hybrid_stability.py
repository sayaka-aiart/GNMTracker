"""Check that the Hybrid corrections respond to motion and discard stale evidence."""

import numpy as np
import pytest

from src import geometry
from src.calibration import GAZE, LIDS, Calibrator, Profile, gaze_channels
from src.outputs import Motion
from src.teacher_response import JAW, PUCKER, TONGUE, Recovery


def observed(*, tongue=0.0, gap=1.0, width=36.0, tip=4.0, reach=-2.0, quality=1.0):
    m = Motion.rest()
    m.blend[TONGUE] = tongue
    data = np.zeros(geometry.COUNT)
    for key, value in (
        ("LipGap", gap),
        ("MouthWidth", width),
        ("TongueContact", tip),
        ("TongueReach", reach),
    ):
        data[geometry.INDEX[key]] = value
    m.geometry_sample = geometry.Sample(data, np.full(geometry.COUNT, quality))
    return m


@pytest.mark.parametrize("hz", [24, 60, 120])
def test_curl_rejects_a_brief_drop_but_preserves_onset_and_retraction(hz):
    p = Profile(strength=100)
    stable = Calibrator(p, hybrid=True)
    baseline = Calibrator(p)
    for c in (stable, baseline):
        c.step(observed(), 0)

    def outputs(i, value, gap):
        m = observed(tongue=value, gap=gap)
        results = [c.step(m, i / hz)[0].blend[TONGUE] for c in (stable, baseline)]
        assert m.blend[TONGUE] == value
        return results

    a, b = outputs(1, 0.55, 8.0)
    assert a == b
    a, b = outputs(2, 0.13, 8.0)
    assert a > b + 0.15
    a, _ = outputs(3, 0.0, 0.0)
    assert a < 0.07


@pytest.mark.parametrize("kwargs", [{"gap": 0.3}, {"tip": -4.0}, {"quality": 0.1}])
def test_no_tongue_hold_with_insufficient_evidence(kwargs):
    def run(hybrid):
        c = Calibrator(Profile(), hybrid=hybrid)
        c.step(observed(tongue=0.50, gap=7.0), 0)
        m = observed(tongue=0.13, **{"gap": 7.0, **kwargs})
        return c.step(m, 0.02)[0].blend[TONGUE]

    assert run(True) == run(False)


def test_missing_frame_does_not_reapply_extra_tongue_smoothing():
    def run(hybrid):
        c = Calibrator(Profile(), hybrid=hybrid)
        c.step(observed(tongue=0.50, gap=7.0), 0.0)
        c.step(None, 0.01)
        return c.step(observed(tongue=0.13, gap=7.0), 0.02)[0].blend[TONGUE]

    assert run(True) == run(False)


def test_tongue_mute_smoothing_off_and_restart():
    p = Profile(strength=100, smooth=0)
    c = Calibrator(p, hybrid=True)
    c.step(observed(tongue=0.50, gap=7.0), 0.0)
    assert c.step(observed(tongue=0.13, gap=7.0), 0.02)[0].blend[TONGUE] == 0.13
    c.clear()
    p.smooth = 38
    p.gains[TONGUE] = 0.0
    assert not c.step(observed(tongue=0.50, gap=7.0), 0.04)[0].blend[TONGUE]


def pucker(state, now, value, *, smooth=38, **kwargs):
    m = observed(**kwargs)
    m.blend[PUCKER] = 0.35
    y = Motion.rest().blend
    y[PUCKER] = value
    y[JAW] = 0.24
    state.apply(y, m, now, smooth=smooth)
    assert y[JAW] == 0.24 and m.blend[PUCKER] == 0.35
    return y[PUCKER]


def test_filter_only_damps_transient_pucker_on_closed_lips():
    state = Recovery()
    start = pucker(state, 0.0, 0.29)
    current = pucker(Recovery(), 0.02, 0.32)
    assert start < pucker(state, 0.02, 0.32) < current
    # A steady rise must not accumulate a delay on the following samples.
    assert pucker(state, 0.04, 0.35) == pytest.approx(
        pucker(Recovery(), 0.04, 0.35), abs=0.005
    )


@pytest.mark.parametrize(
    "change",
    [{"tongue": 0.20}, {"gap": 5.0}, {"width": 28.0}, {"quality": 0.2}, {"smooth": 0}],
)
def test_pucker_guard_and_discontinuities(change):
    state = Recovery()
    pucker(state, 0.0, 0.29)
    assert pucker(state, 0.02, 0.32, **change) == pucker(
        Recovery(), 0.02, 0.32, **change
    )
    assert pucker(state, 0.32, 0.29) == pucker(Recovery(), 0.32, 0.29)
    assert pucker(state, 0.30, 0.32) == pucker(Recovery(), 0.30, 0.32)


def test_downward_blink_artifact_is_reduced_without_freezing_a_wink():
    def run(closure, hybrid):
        p = Profile(strength=100, smooth=0)
        p.gains[LIDS[0]] = 0
        c = Calibrator(p, hybrid=hybrid)
        c.step(Motion.rest(), 0.0)
        m = Motion.rest()
        m.blend[LIDS] = closure
        m.pose[6:8] = 14.0, 12.0
        y = c.step(m, 0.02)[0]
        np.testing.assert_allclose(
            y.blend[GAZE], gaze_channels(y.pose[6:].reshape(2, 3)[::-1])
        )
        return y.pose

    assert run([0.98, 0.6], True)[6] < run([0.98, 0.6], False)[6]
    np.testing.assert_array_equal(run([0.98, 0.0], True), run([0.98, 0.0], False))


def test_coherent_glance_is_restored_only_while_reopening():
    def run(first, second, missed=False):
        c = Calibrator(Profile(strength=100, smooth=0), hybrid=True)
        m = Motion.rest()
        m.blend[LIDS] = first
        c.step(m, 0.0)
        if missed:
            c.step(None, 0.01)
        m.blend[LIDS] = 0.55
        m.pose[[7, 10]] = second
        return c.step(m, 0.02)[0].pose[7]

    assert run(1.0, (12.0, 13.0)) == pytest.approx(12.0)
    assert run(0.0, (12.0, 13.0)) < 12.0
    assert run(1.0, (12.0, -13.0)) < 12.0
    assert run(1.0, (12.0, 13.0), missed=True) < 12.0
