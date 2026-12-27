"""Regressions for short expression peaks, crop reuse and 30 Hz playout."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from src import area, response
from src.calibration import Profile
from src.detail import landmark_median, lengths_2d
from src.outputs import Motion
from src.resample import MAX_DELAY, PERIOD, PlayoutDelay


def calibrated():
    neutral = [0.0] * 64
    neutral[response.PUFF] = 1e-5
    return Profile(neutral=neutral, strength=100, expression_response=True)


@pytest.mark.parametrize("i", [0, 1])
def test_squeeze_needs_independent_evidence_and_keeps_the_other_side_quiet(i):
    p = calibrated()
    m = Motion.rest()
    k = response.EYE_SQUINT[i]
    m.blend[k] = 0.24
    m.blend[response.LIDS[i]] = 0.31
    before = response.refine(m, p).blend[k]
    m.blend[response.SQUINT[i]] = 0.26
    m.blend[response.BROW_DOWN[i]] = 0.33
    out = response.refine(m, p)
    assert before < 0.5 < out.blend[k]
    assert out.blend[response.EYE_SQUINT[1 - i]] == 0
    m.blend[response.DOWN[i]] = 0.62
    assert response.refine(m, p).blend[k] == pytest.approx(0.24)
    m.blend[response.DOWN[i]] = 0
    m.pose[1] = 38
    assert response.refine(m, p).blend[k] == pytest.approx(0.24)
    m.pose[1] = 0
    p.gains[k] = 0.4
    m.blend[k] *= 0.4
    assert 0 < response.refine(m, p).blend[k] <= 0.4


@pytest.mark.parametrize("i", [0, 1])
def test_contraction_during_wink_requires_signal_on_both_sides(i):
    p = calibrated()
    m = Motion.rest()
    m.blend[response.LIDS[i]] = 1
    m.blend[response.BROW_DOWN[i]] = 0.36
    k, other = response.EYE_SQUINT[i], response.EYE_SQUINT[1 - i]
    m.blend[k] = 0.28
    assert response.refine(m, p).blend[other] == 0
    m.blend[other] = 0.25
    hard = response.refine(m, p)
    m.blend[response.BROW_DOWN[i]] = 0
    soft = response.refine(m, p)
    assert hard.blend[other] > soft.blend[other] + 0.1
    assert hard.blend[k] > soft.blend[k]
    m.blend[k] = 0
    m.blend[response.BROW_DOWN[i]] = 0.36
    assert response.refine(m, p).blend[other] == soft.blend[other]


def test_smile_blink_and_raised_brow_cannot_invent_tension():
    p = calibrated()
    m = Motion.rest()
    m.blend[response.LIDS] = 1
    m.blend[response.SMILE] = 0.9
    m.blend[list(response.SQUINT)] = 0.66
    m.blend[list(response.BROW_DOWN)] = 0.7
    out = response.refine(m, p)
    np.testing.assert_array_equal(out.blend[list(response.EYE_SQUINT)], [0, 0])
    np.testing.assert_array_equal(out.blend[response.LIDS], [1, 1])


@pytest.mark.parametrize("veto", ["turn", "side", "talk", "smile", "pucker_only", "no_ref"])
def test_small_puff_with_relaxed_lips_requires_bilateral_sealed_contact(veto):
    p = calibrated()
    m = Motion.rest()
    m.blend[response.PUCKER] = 0.32
    m.blend[response.OPEN], m.blend[response.CLOSE] = 0.02, 0.012
    m.cheeks = np.array([4.4e-6, 4.2e-6])
    m.blend[response.PUFF] = max(m.cheeks)
    assert response.refine(m, p).blend[response.PUFF] > 0.32
    if veto == "turn":
        m.pose[1] = 24
    if veto == "side":
        m.cheeks[1] = 0
    if veto == "talk":
        m.blend[response.OPEN] = 0.19
    if veto == "smile":
        m.blend[response.SMILE] = 0.55
    if veto == "pucker_only":
        m.cheeks[:] = 0
        m.blend[response.PUCKER] = 0.9
    if veto == "no_ref":
        p.neutral = None
    assert response.refine(m, p).blend[response.PUFF] < 0.08


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_2d_fit_residuals_and_eight_point_median_are_unchanged(dtype):
    rng = np.random.default_rng(725)
    a = rng.normal(size=(729, 4)).astype(dtype)
    for v in (a[:, :2], a[:, ::2], a[::-1, 3:1:-1]):
        np.testing.assert_array_equal(lengths_2d(v), np.linalg.norm(v, axis=1))
    groups = a[:720, :2].reshape(90, 8, 2).transpose(0, 2, 1)
    groups[9, 0, 1] = np.nan
    np.testing.assert_array_equal(landmark_median(groups), np.median(groups, axis=-1))


def test_prescale_scratch_is_local_and_inaccessible_pixels_are_guarded():
    barrier = Barrier(2)
    affine = np.array([[0.5, 0, -12], [0, 0.5, -9]])

    def worker(fill):
        image = area._prescale_buffer(140, 270, 18, 13, affine)
        image.fill(fill)
        barrier.wait(timeout=5)
        again = area._prescale_buffer(140, 256, 18, 13, affine)
        assert np.shares_memory(image, again)
        assert (again == fill).all()
        for x, y, m in [(24, 13, affine), (18, 18, affine), (18, 13, np.eye(2, 3))]:
            safe = area._prescale_buffer(140, 256, x, y, m)
            assert not np.shares_memory(safe, image) and not safe.any()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, [51, 177]))


def cadence(slow, tail, fast=0.012):
    clock = PlayoutDelay()
    for i in range(49):
        stamp = 8 + 2 * PERIOD * i
        cost = slow + tail if i == 47 else (slow if i % 3 == 0 else fast)
        clock.observe(stamp, stamp + cost, True)
    return clock


def test_paired_margin_only_shrinks_for_predictable_alternating_fits():
    slow = 0.035
    steady = cadence(slow, 0.0, slow)
    paired = cadence(slow, 0.003)
    spike = cadence(slow, 0.021)
    assert paired.paired and paired.goal < steady.goal
    assert paired.goal >= slow + PERIOD + 0.00069
    assert spike.goal == pytest.approx(steady.goal)
    assert cadence(0.095, 0.005).goal == MAX_DELAY
