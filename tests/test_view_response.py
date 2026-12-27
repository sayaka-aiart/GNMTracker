"""View compensation on synthetic inputs only, with no phone or camera."""

from dataclasses import replace

import numpy as np
import pytest

from src import regional, response
from src.calibration import GAZE, LIDS, Calibrator, Profile, align_gaze, gaze_channels
from src.outputs import INDEX, Motion


def profile(**changes):
    p = Profile(neutral=[0.0] * 64, expression_response=True, strength=100, smooth=38)
    return replace(p, **changes)


def glance(pitch=0, yaw=0, eyes=(-4, 13, -1, 4), blink=(0, 0)):
    m = Motion.rest()
    m.pose[:2] = pitch, yaw
    m.pose[[6, 7, 9, 10]] = eyes
    m.gaze_scale = np.ones((2, 4))
    m.blend[GAZE] = gaze_channels(m.pose[6:].reshape(2, 3)[::-1])
    m.blend[LIDS] = blink
    return m


def assert_consistent(m):
    expected = gaze_channels(m.pose[6:].reshape(2, 3)[::-1]) * m.gaze_scale
    np.testing.assert_allclose(m.blend[GAZE], np.minimum(1, expected))


@pytest.mark.parametrize("pitch,yaw", [(18, 33), (-36, 25), (37, -60)])
def test_head_turn_alone_never_creates_a_glance_or_an_expression(pitch, yaw):
    m = glance(pitch, yaw, (0, 0, 0, 0))
    out = Calibrator(profile()).step(m, 3.0)[0]
    np.testing.assert_array_equal(out.pose[6:], 0)
    np.testing.assert_array_equal(out.blend, 0)


def test_angular_correction_tracks_signs_and_reflection_exactly_once():
    p = profile()
    m = glance(18, -27)
    reflected = response.reflect(m)
    inverted = glance(-18, 27)
    align_gaze(m, p)
    align_gaze(reflected, replace(p, iphone_axes=True))
    align_gaze(inverted, replace(p, signs=[-1, -1, 1]))
    np.testing.assert_allclose(reflected.pose, response.reflect(m).pose)
    np.testing.assert_allclose(reflected.blend, response.reflect(m).blend)
    np.testing.assert_allclose(inverted.pose[6:], m.pose[6:])
    np.testing.assert_array_equal(inverted.blend, m.blend)
    assert_consistent(m)


def test_projection_bounds_shift_and_conserves_intentional_convergence():
    for direction in (-1, 1):
        m = glance(70 * direction, -65 * direction, (12, 15, 11, 19))
        original = m.pose[6:].reshape(2, 3).mean(axis=0)
        align_gaze(m, profile())
        change = m.pose[6:].reshape(2, 3).mean(axis=0) - original
        assert abs(change[0]) <= 8 and abs(change[1]) <= 9
        m = glance(20, 31, (0, 18, 0, -15))
        align_gaze(m, profile())
        np.testing.assert_array_equal(m.pose[[7, 10]], [18, -15])
        m = glance(0, 0, (0, -18, 0, 15))
        align_gaze(m, profile())
        assert 0 <= m.pose[10] - m.pose[7] < 1
        assert_consistent(m)


def test_blink_preserves_the_projected_gaze_then_releases_on_first_open_frame():
    p, state = profile(), response.PressureFilter()
    first = glance(7, -21)
    align_gaze(first, p, state, 1)
    previous = first.pose.copy()
    for t in (1.02, 1.09, 1.15, 1.20):
        closed = glance(-17, 22, (16, -14, 2, -19), (0.90, 0.87))
        closed.gaze_scale[1, 2] = 0
        align_gaze(closed, p, state, t)
        np.testing.assert_array_equal(closed.pose[6:], previous[6:])
        np.testing.assert_array_equal(closed.pose[:2], [-17, 22])
        assert closed.blend[INDEX["eyeLookInRight"]] == 0
        assert_consistent(closed)
    fresh = glance(-6, 10, (2, -12, -2, -6))
    reopened = glance(-6, 10, (2, -12, -2, -6))
    align_gaze(fresh, p)
    align_gaze(reopened, p, state, 1.22)
    np.testing.assert_array_equal(reopened.pose, fresh.pose)
    assert not np.array_equal(reopened.pose[6:], previous[6:])


@pytest.mark.parametrize("blink", [(1, 0), (0, 1), (0.5, 0.99), (0.94, 0.52)])
def test_wink_does_not_reuse_a_previous_glance(blink):
    s, p = response.PressureFilter(), profile()
    align_gaze(glance(), p, s, 0)
    m = glance(20, -8, (13, -4, 9, -8), blink)
    original = m.pose.copy()
    align_gaze(m, p, s, 0.016)
    np.testing.assert_array_equal(m.pose, original)
    assert s.gaze is None


@pytest.mark.parametrize("now", [None, 0.99, 1, 1.11])
def test_gaze_hold_clears_on_loss_gap_or_clock_reset(now):
    s, p = response.PressureFilter(), profile()
    align_gaze(glance(), p, s, 1)
    m = glance(eyes=(1, 2, 3, 4), blink=(1, 1))
    original = m.pose.copy()
    align_gaze(m, p, s, now)
    assert s.gaze is None
    np.testing.assert_array_equal(m.pose, original)


def test_sustained_partial_squint_does_not_lock_the_eyes():
    s, p = response.PressureFilter(), profile()
    m = glance()
    align_gaze(m, p, s, 0)
    for t in (0.02, 0.09, 0.16):
        partial = glance(eyes=(3, -12, 2, -7), blink=(0.50, 0.53))
        align_gaze(partial, p, s, t)
        if t < 0.14:
            np.testing.assert_array_equal(partial.pose, m.pose)
    assert partial.pose[7] < 0 and partial.pose[10] < 0


def test_blink_hold_cannot_cross_a_change_of_output_axes():
    s, p = response.PressureFilter(), profile(iphone_axes=False)
    align_gaze(glance(), p, s, 1)
    m = glance(eyes=(0, -12, 0, -13), blink=(1, 1))
    original = m.pose.copy()
    align_gaze(m, replace(p, iphone_axes=True), s, 1.017)
    np.testing.assert_array_equal(m.pose, original)
    assert s.gaze is None


@pytest.mark.parametrize("side", [0, 1])
def test_local_crease_is_required_during_chewing_and_survives_mirroring(side):
    p = profile()
    m = Motion.rest()
    m.pose[:2] = 8, 21
    for pair in (regional.SMILE, regional.TRAVEL, regional.JAW_TRAVEL, regional.UPPER):
        m.blend[pair[side]] = 0.4
    regional.adjust(m, p)
    assert not m.blend[list(regional.CHEEK)].any()
    m.blend[regional.CHEEK[side]] = 0.11
    m.blend[regional.SQUINT[side]] = 0.16
    m.blend[regional.BROW[side]] = 0.09
    mirrored = response.reflect(m)
    regional.adjust(m, p)
    regional.adjust(mirrored, p)
    np.testing.assert_allclose(mirrored.blend, response.reflect(m).blend)
    assert m.blend[regional.CHEEK[side]] > 0.15
    for pair in (regional.CHEEK, regional.BROW, regional.SQUINT):
        assert m.blend[pair[1 - side]] == 0
    assert m.blend[INDEX["cheekPuff"]] == 0


@pytest.mark.parametrize("side", [0, 1])
def test_turn_recovers_a_partly_obscured_brow_only_with_local_evidence(side):
    def lower(yaw, weight):
        m = Motion.rest()
        m.pose[:2] = -12, yaw
        m.blend[regional.BROW[side]] = weight
        m.blend[regional.BROW[1 - side]] = 0.30
        regional.adjust(m, profile())
        return m.blend[regional.BROW[side]]

    assert lower(25, 0) == 0
    assert lower(25, 0.018) > lower(0, 0.018) > 0
    assert lower(25, 0.94) == pytest.approx(0.94)
