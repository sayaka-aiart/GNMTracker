"""Cross-talk, measured movement and CPU deadlines in the calibrated path."""

import numpy as np
import pytest

from src import response as r
from src.calibration import Profile
from src.detail import IRIS, LIP_TOP, LOWER, UPPER, PriorCache, scratch_median
from src.outputs import Motion


def registered():
    ref = [0.0] * 64
    ref[r.LIDS[0]], ref[r.LIDS[1]] = 0.16, 0.15
    ref[r.MOUTH[0]] = 0.11
    return Profile(neutral=ref, strength=100, smooth=38, expression_response=True)


def pressed(i):
    m = Motion.rest()
    m.blend[r.PRESS[i]] = 0.75
    m.blend[r.PUCKER] = 0.27
    m.blend[r.MOUTH[i]] = 0.24
    m.blend[r.JAW[i]] = 0.06
    m.blend[r.OPEN] = m.blend[r.CLOSE] = 0.04
    m.cheeks = np.zeros(2)
    m.cheeks[i] = m.blend[r.PUFF] = 0.0025
    m.chewing = np.array([*m.cheeks, 0.14])
    return m


@pytest.mark.parametrize("side", [0, 1])
def test_side_pressure_needs_local_evidence_and_does_not_spread(side):
    m, p = pressed(side), registered()
    before = m.blend.copy()
    out = r.balance(m, p)
    assert 0.4 < out.blend[r.PUFF] == out.cheeks[side] == out.chewing[side]
    assert out.cheeks[1 - side] == out.chewing[1 - side] == 0
    assert out.chewing[2] == 0.14
    assert out.blend[r.PUCKER] == m.blend[r.PUCKER]
    np.testing.assert_array_equal(m.blend, before)
    assert m.cheeks[side] == m.chewing[side] == before[r.PUFF]
    m.cheeks[side] = m.blend[r.PUFF] = 0
    assert r.balance(m, p).blend[r.PUFF] == 0


@pytest.mark.parametrize(
    "veto",
    [
        "kiss",
        "jaw",
        "press",
        "funnel",
        "smile",
        "open",
        "turn",
        "opposite",
        "registered",
        "disabled",
        "neutral",
    ],
)
def test_side_puff_vetoes(veto):
    m, p = pressed(1), registered()
    if veto == "turn":
        m.pose[1] = 30
    elif veto == "registered":
        p.cheek_full = [0.6, 0.7]
    elif veto == "disabled":
        p.gains[r.PUFF] = 0
        m.cheeks[:] = m.blend[r.PUFF] = 0
    elif veto == "neutral":
        p.neutral = None
    else:
        k, value = {
            "kiss": (r.PUCKER, 0.92),
            "press": (r.PRESS[1], 0.0),
            "smile": (r.SMILE[0], 0.61),
            "funnel": (r.FUNNEL, 0.42),
            "open": (r.OPEN, 0.25),
            "jaw": (r.JAW[1], 0.26),
            "opposite": (r.MOUTH[0], 0.60),
        }[veto]
        m.blend[k] = value
    np.testing.assert_array_equal(r.balance(m, p).cheeks, m.cheeks)


def test_confirmed_side_puff_bridges_short_lip_fit_dip_without_latching():
    p, state = registered(), r.PressureFilter()
    m = pressed(1)
    start = r.balance(m, p, state, 1.0).cheeks[1]
    m.blend[r.PUCKER] = 0.11
    for t in (1.016, 1.033):
        assert r.balance(m, p, state, t).cheeks[1] == pytest.approx(start)
    assert r.balance(m, p, state, 1.068).cheeks[1] < 0.05
    r.balance(pressed(1), p, state, 2.0)
    m.blend[r.OPEN] = 0.24
    assert r.balance(m, p, state, 2.016).cheeks[1] == m.cheeks[1]
    assert state.side_contact is None


def test_no_unbounded_pressure_hold_or_transfer_after_gap():
    p, state = registered(), r.PressureFilter()
    m = pressed(0)
    assert r.balance(m, p, state, 1.0).cheeks[0] > 0.4
    m.cheeks[0] = m.blend[r.PUFF] = 0
    assert r.balance(m, p, state, 1.06).cheeks[0] > 0.4
    assert r.balance(m, p, state, 1.19).cheeks[0] == 0
    for gap, stamp in [
        (Motion.rest(), None),
        (pressed(1), 2.02),
        (Motion.rest(), 2.02),
    ]:
        r.balance(pressed(0), p, state, 2.0)
        r.balance(gap, p, state, stamp)
        assert r.balance(m, p, state, 2.04).cheeks[0] == 0
    p.smooth = 0
    r.balance(pressed(0), p, state, 3)
    assert r.balance(m, p, state, 3.03).cheeks[0] == 0


@pytest.mark.parametrize("i", [0, 1])
def test_lateral_stretch_keeps_bilateral_shape_and_chewing_direction(i):
    m, p = pressed(i), registered()
    m.blend[r.PUCKER] = 0
    m.blend[r.DIMPLE[i]] = 0.4
    m.blend[r.MOUTH[i]] = 0.72
    m.blend[r.JAW[i]] = 0.62
    m.cheeks[i] = m.blend[r.PUFF] = m.chewing[i] = 0.38
    m.mouth_position = np.array([0.73, -0.11, -0.55]) * (1 if i == 0 else -1)
    out = r.balance(m, p)
    assert 0.06 <= out.cheeks[i] == out.chewing[i] < 0.15
    assert 0.54 < out.blend[r.MOUTH[i]] < 0.68
    assert 0.16 < out.blend[r.JAW[i]] < 0.25
    assert abs(out.mouth_position[0]) < 0.73
    np.testing.assert_array_equal(out.mouth_position[1:], m.mouth_position[1:])
    m.cheeks[1 - i] = 0.32
    np.testing.assert_array_equal(r.balance(m, p).cheeks, m.cheeks)


@pytest.mark.parametrize("i", [0, 1])
def test_pair_needs_two_closing_lids_and_preserves_wink_and_registered_span(i):
    p, m = registered(), Motion.rest()
    strong, weak = r.LIDS[i], r.LIDS[1 - i]
    m.blend[strong], m.blend[weak] = 0.88, 0.27
    m.blend[list(r.EYE_SQUINT)] = 0.7
    v = r.balance(m, p)
    assert 0.75 < v.blend[weak] < v.blend[strong] <= 1
    assert v.blend[r.EYE_SQUINT[i]] < 0.35
    m.blend[weak] = 0.035
    np.testing.assert_array_equal(r.balance(m, p).blend, m.blend)
    m.blend[weak] = 0.18
    m.blend[r.WIDE[1 - i]] = 0.22
    np.testing.assert_array_equal(r.balance(m, p).blend, m.blend)
    m.blend[r.WIDE[1 - i]] = 0
    p.closed = [0.84, 0.89]
    np.testing.assert_array_equal(r.balance(m, p).blend[r.LIDS], m.blend[r.LIDS])
    p.closed = None
    p.gains[weak] = 0.40
    assert r.balance(m, p).blend[weak] <= 0.40
    p.gains[weak] = m.blend[weak] = 0
    np.testing.assert_array_equal(r.balance(m, p).blend, m.blend)


@pytest.mark.parametrize("i", [0, 1])
def test_visible_squint_requires_independent_tension_and_respects_wide_eye(i):
    m, p = Motion.rest(), registered()
    other = r.EYE_SQUINT[1 - i]
    m.blend[r.LIDS[i]] = 0.24
    m.blend[r.BROW_DOWN[i]] = 0.5
    m.blend[r.SQUINT[i]] = 0.29
    m.blend[r.EYE_SQUINT[i]] = 0.73
    assert r.balance(m, p).blend[other] == 0
    m.blend[other] = 0.20
    assert r.balance(m, p).blend[other] > 0.50
    m.blend[r.WIDE[i]] = 0.45
    np.testing.assert_array_equal(r.balance(m, p).blend, m.blend)


def test_output_mirror_is_applied_once_without_feedback():
    m, p = pressed(1), registered()
    m.blend[r.LIDS] = [0.83, 0.54]
    p.iphone_axes = True
    v = r.apply(m, p)
    sensor = r.balance(r.refine(r.shape(m, p), p), p)
    r.regional.adjust(sensor, p)
    expected = r.reflect(sensor)
    np.testing.assert_array_equal(v.blend, expected.blend)
    np.testing.assert_array_equal(v.cheeks, expected.cheeks)
    assert v.blend[r.MOUTH[0]] > 0 and v.blend[r.MOUTH[1]] == 0
    p.expression_response = False
    np.testing.assert_array_equal(r.apply(m, p).blend, r.reflect(m).blend)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_disposable_median_matches_numpy_with_invalid_and_partial_landmarks(dtype):
    rng = np.random.default_rng(46)
    for n in (1, 4, 425, 632, 728, 729):
        v = rng.normal(size=n).astype(dtype)
        for special in (np.inf, 0, np.nan):
            v[0] = special
            np.testing.assert_equal(scratch_median(v.copy()), np.median(v))


@pytest.mark.parametrize("order", ["C", "F"])
def test_pan_only_allows_one_precise_60hz_translation_and_checks_local_motion(order):
    ref = np.array(
        np.random.default_rng(52).normal(size=(729, 2)), dtype="f", order=order
    )
    valid = np.ones(729, bool)
    cache = PriorCache()
    cache.remember(object(), ref, 0.0)
    q = ref + np.array([8, 0], dtype="f")

    def can(pts=q, dt=1 / 60, sigma=0.004, pan=True):
        return cache.reusable(pts, valid, 200, sigma, dt, pan=pan)

    assert can() and not can(pan=False)
    assert not can(dt=1 / 30) and not can(sigma=0.008)
    assert not can(q + [5, 0]) and not can(q + [0, 3])
    for region in (UPPER[0], LOWER[1], IRIS[0], LIP_TOP, [135]):
        shifted = q.copy()
        shifted[region, 0] += 2.2
        assert not can(shifted)
    valid[2] = False
    assert can()
    valid[172] = False
    assert not can()
    valid[172] = True
    valid[:24] = False
    assert not can()
    valid[:] = True
    cache.age = 1
    assert not can()
    np.testing.assert_array_equal(cache.pts, ref)
