"""Output response checks independent of the comparison clips and device."""

from dataclasses import replace

import numpy as np
import pytest

from src import regional as region
from src import response as r
from src.calibration import Profile
from src.outputs import INDEX, Motion


def calibrated():
    return Profile(
        neutral=[0.0] * 64, strength=100, smooth=38, expression_response=True
    )


def face(**weights):
    m = Motion.rest()
    for name, weight in weights.items():
        m.blend[INDEX[name]] = weight
    return m


def mapped(m, p=None, state=None, now=None):
    m = replace(
        m, blend=m.blend.copy(), corners=None if m.corners is None else m.corners.copy()
    )
    region.adjust(m, p or calibrated(), state, now)
    return m


@pytest.mark.parametrize("pitch", [-27, 0, 25])
def test_pose_and_gaze_cannot_create_expressions_at_rest(pitch):
    p = calibrated()
    m = Motion.rest()
    m.pose[0] = pitch
    m.blend[list(r.UP)] = 0.71
    out = r.apply(m, p, pressure_filter=r.PressureFilter(), now=3.0)
    assert not out.blend[list(region.OUTPUTS)].any()
    np.testing.assert_array_equal(out.pose, m.pose)


@pytest.mark.parametrize("side", [0, 1])
def test_squint_support_and_downward_brow_are_local(side):
    m = Motion.rest()
    m.blend[region.SQUINT[side]] = 0.17
    m.blend[region.BROW[side]] = 0.43
    m.blend[region.CHEEK[side]] = 0.20
    normal = mapped(m)
    m.pose[0] = 14
    up = mapped(m)
    assert up.blend[region.SQUINT[side]] > normal.blend[region.SQUINT[side]]
    assert up.blend[region.SQUINT[1 - side]] == 0
    m.pose[0] = 0
    m.blend[list(region.DOWN)] = 0.50
    down = mapped(m)
    assert down.blend[region.BROW[side]] < normal.blend[region.BROW[side]]
    assert down.blend[region.BROW[1 - side]] == 0
    m.blend[region.SQUINT[side]] = 0.88
    assert mapped(m).blend[region.SQUINT[side]] >= 0.88


@pytest.mark.parametrize("side", [0, 1])
def test_open_mouth_weakens_press_and_requires_local_spread(side):
    m = Motion.rest()
    m.blend[region.JAW] = 0.55
    np.testing.assert_array_equal(mapped(m).blend, m.blend)
    m.blend[region.LOWER[side]] = 0.50
    m.blend[region.PRESS[side]] = 0.60
    open_mouth = mapped(m)
    for keys in (region.STRETCH, region.UPPER):
        assert open_mouth.blend[keys[side]] > 0.04
        assert open_mouth.blend[keys[1 - side]] == 0
    m.blend[region.LOWER[side]] = m.blend[region.JAW] = 0
    closed = mapped(m)
    assert closed.blend[region.PRESS[side]] > open_mouth.blend[region.PRESS[side]]
    assert closed.blend[region.PRESS[1 - side]] == 0
    assert closed.blend[region.CHIN] > open_mouth.blend[region.CHIN]


@pytest.mark.parametrize(
    "name",
    [
        "jawForward",
        "mouthPucker",
        "mouthFunnel",
        "mouthRollUpper",
        "mouthRollLower",
        "mouthShrugUpper",
    ],
)
def test_depth_and_rounding_alone_pass_through(name):
    m = face(**{name: 0.68})
    np.testing.assert_array_equal(mapped(m).blend, m.blend)


@pytest.mark.parametrize("side", [0, 1])
def test_eye_opening_corroborates_only_the_local_brow(side):
    m = Motion.rest()
    m.blend[list(region.OUTER)] = 0.15
    quiet = mapped(m)
    m.blend[region.WIDE[side]] = 0.23
    raised = mapped(m)
    near, far = region.OUTER[side], region.OUTER[1 - side]
    assert 0 < quiet.blend[near] < raised.blend[near]
    assert raised.blend[far] == quiet.blend[far]
    m.blend[list(region.OUTER)] = 0
    m.pose[0] = 15
    assert not mapped(m).blend[[region.INNER, near, far]].any()
    m.blend[near] = 0.96
    m.blend[region.WIDE[side]] = 0
    assert mapped(m).blend[near] == pytest.approx(0.96)


def test_lower_lip_relaxes_in_stages_as_the_seal_breaks():
    m = face(mouthPressLeft=0.23, mouthLowerDownLeft=0.06)
    curves = []
    for jaw in (0.0, 0.14, 0.25, 0.42):
        m.blend[region.JAW] = jaw
        curves.append(mapped(m).blend)
    shut, small, talking, wide = curves
    assert shut[region.CHIN] > small[region.CHIN] > talking[region.CHIN] > 0
    assert shut[region.ROLL_LOWER] > small[region.ROLL_LOWER] > 0
    assert talking[region.ROLL_LOWER] == wide[region.CHIN] == 0
    assert shut[region.PRESS[0]] > small[region.PRESS[0]] > wide[region.PRESS[0]]
    assert all(row[region.PRESS[1]] == 0 for row in curves)
    m.blend[region.CHIN] = 0.62
    assert mapped(m).blend[region.CHIN] == pytest.approx(0.62)


def test_overlapping_lips_and_grin_have_different_upper_rolls():
    m = face(jawOpen=0.16)
    assert mapped(m).blend[region.ROLL_UPPER] == 0
    m.blend[region.CLOSE] = 0.12
    tucked = mapped(m).blend[region.ROLL_UPPER]
    m.blend[list(region.UPPER)] = 0.24
    assert 0 < mapped(m).blend[region.ROLL_UPPER] < tucked
    m.blend[region.ROLL_UPPER] = 0.4
    assert mapped(m).blend[region.ROLL_UPPER] == pytest.approx(0.4)


@pytest.mark.parametrize("side", [0, 1])
def test_spread_tracks_speech_and_a_grin_reduces_only_the_local_drop(side):
    m = Motion.rest()
    m.blend[region.LOWER[side]] = 0.12
    stretch, other = region.STRETCH[side], region.STRETCH[1 - side]
    m.blend[region.JAW] = 0.20
    small = mapped(m)
    m.blend[region.JAW] = 0.55
    large = mapped(m)
    assert large.blend[stretch] > small.blend[stretch] + 0.08
    assert small.blend[other] == large.blend[other] == 0
    m.blend[list(region.FROWN)] = 0.11
    resting = mapped(m)
    m.blend[region.SMILE[side]] = 0.37
    m.blend[region.DIMPLE[side]] = 0.18
    grin = mapped(m)
    near, far = region.FROWN[side], region.FROWN[1 - side]
    assert 0 < grin.blend[near] < 0.5 * resting.blend[near]
    assert grin.blend[far] == resting.blend[far]
    m.blend[near] = 0.74
    assert mapped(m).blend[near] == pytest.approx(0.74)


def test_no_retarget_without_reference_or_valid_sample():
    p = calibrated()
    m = face(eyeSquintLeft=0.23, mouthPressRight=0.25)
    np.testing.assert_array_equal(mapped(m, replace(p, neutral=None)).blend, m.blend)
    np.testing.assert_array_equal(mapped(m, p, r.PressureFilter(), None).blend, m.blend)
    np.testing.assert_array_equal(
        r.apply(m, replace(p, expression_response=False)).blend, m.blend
    )


@pytest.mark.parametrize("key", region.OUTPUTS)
def test_gain_is_applied_once_and_mute_has_final_say(key):
    p = calibrated()
    m = Motion.rest()
    m.blend.fill(0.15)
    a = mapped(m, p)
    p.gains[key] = 0.4
    m.blend[key] *= p.gains[key]
    assert mapped(m, p).blend[key] == pytest.approx(a.blend[key] * 0.4)
    state = r.PressureFilter()
    mapped(m, p, state, 1)
    p.gains[key] = 0
    assert mapped(m, p, state, 1.02).blend[key] == 0


@pytest.mark.parametrize("dt", [0.0, -0.01, 0.20])
def test_smoothing_does_not_cross_gaps_or_reversed_clock(dt):
    p = calibrated()
    s = r.PressureFilter()
    m = face(mouthPressLeft=0.42, eyeSquintRight=0.23)
    mapped(m, p, s, 1.0)
    a = face(mouthPressLeft=0.22, eyeSquintRight=0.13)
    np.testing.assert_array_equal(mapped(a, p, s, 1 + dt).blend, mapped(a, p).blend)
    s.reset_cues()
    assert s.regional is None


def test_weak_motion_filter_has_no_hold_on_zero_and_resets_on_loss():
    p = calibrated()
    s = r.PressureFilter()
    a = face(browDownLeft=0.15)
    b = face(browDownLeft=0.22)
    k = region.BROW[0]
    first = mapped(a, p, s, 1.0).blend[k]
    second = mapped(b, p, s, 1.016).blend[k]
    assert first < second < mapped(b).blend[k]
    assert mapped(Motion.rest(), p, s, 1.032).blend[k] == 0
    r.apply(a, p, pressure_filter=s, now=None)
    assert s.regional is None
    p.smooth = 0
    np.testing.assert_array_equal(mapped(a, p, s, 1.038).blend, mapped(a, p).blend)


def test_no_feedback_or_double_reflection_on_signed_corner_and_cheek():
    p = calibrated()
    m = face(mouthFrownLeft=0.21, mouthSmileRight=0.35, cheekPuff=0.33)
    m.corners = np.array([-0.26, 0.40])
    m.cheeks = np.array([0.33, 0.12])
    m.mouth_position = np.array([0.12, -0.21, 0.09])
    before = m.blend.copy()
    direct = r.apply(m, p)
    reverse = r.apply(m, replace(p, iphone_axes=True))
    assert direct.corners[0] < 0 < direct.corners[1]
    assert direct.corners[1] == m.corners[1]
    np.testing.assert_array_equal(reverse.blend, r.reflect(direct).blend)
    np.testing.assert_array_equal(reverse.corners, direct.corners[::-1])
    np.testing.assert_array_equal(reverse.cheeks, direct.cheeks[::-1])
    np.testing.assert_array_equal(m.blend, before)
    np.testing.assert_array_equal(m.corners, [-0.26, 0.4])


def test_all_other_channels_are_untouched_under_random_extremes():
    p = calibrated()
    rng = np.random.default_rng(2048)
    s = r.PressureFilter()
    remaining = [i for i in range(52) if i not in region.OUTPUTS]
    for i in range(120):
        m = Motion(rng.random(52), rng.uniform(-35, 35, 12))
        p.gains = rng.uniform(0.001, 3, 52).tolist()
        p.strength = int(rng.integers(10, 251))
        z = mapped(m, p, s, i / 60)
        np.testing.assert_array_equal(z.blend[remaining], m.blend[remaining])
        np.testing.assert_array_equal(z.pose, m.pose)
        assert np.isfinite(z.blend).all() and z.blend.min() >= 0 and z.blend.max() <= 1


@pytest.mark.parametrize("side", [0, 1])
def test_dimple_needs_local_tension_and_does_not_follow_a_grin_or_slide(side):
    p = calibrated()
    m = Motion.rest()
    key = region.DIMPLE[side]
    # Translation alone and a smile with no supporting crease remain quiet.
    m.blend[region.TRAVEL[side]] = 0.54
    m.blend[region.SMILE[side]] = 0.52
    assert not mapped(m, p).blend[list(region.DIMPLE)].any()
    m.blend[region.PRESS[side]] = 0.29
    hinted = mapped(m, p)
    assert 0.02 < hinted.blend[key] < 0.13
    assert hinted.blend[region.DIMPLE[1 - side]] == 0
    m.blend[key] = 0.95
    assert hinted.blend[key] < mapped(m, p).blend[key] < 0.25
    m.blend[region.SMILE[side]] = 0
    assert mapped(m, p).blend[key] < 0.08
    m.blend[region.TRAVEL[side]] = 0
    assert mapped(m, p).blend[key] > 0.65
    m.blend[key] = 0.40
    assert mapped(m, p).blend[key] >= 0.06


@pytest.mark.parametrize("side", [0, 1])
def test_pressed_lips_need_local_pressure_and_contact(side):
    p = calibrated()
    m = face(
        jawOpen=0.01,
        mouthUpperUpLeft=0.24,
        mouthUpperUpRight=0.20,
        mouthShrugLower=0.22,
        mouthSmileLeft=0.35,
        mouthSmileRight=0.35,
    )
    k = region.PRESS[side]
    m.blend[k] = 0.31
    solid = mapped(m, p)
    assert solid.blend[k] >= 0.50
    assert solid.blend[region.PRESS[1 - side]] < 0.20
    m.blend[region.JAW] = 0.45
    assert mapped(m, p).blend[k] < 0.05
    m.blend[region.JAW] = 0
    m.blend[k] = 0.94
    m.blend[list(region.UPPER)] = 0
    m.blend[region.CHIN] = 0.055
    still = mapped(m, p)
    m.blend[region.TRAVEL[side]] = 0.48
    moving = mapped(m, p)
    assert moving.blend[k] < 0.5 < still.blend[k]
    assert moving.blend[region.TRAVEL[side]] == 0.48


@pytest.mark.parametrize("gain", [0.25, 1.0, 2.5])
@pytest.mark.parametrize("pitch", [-18, 0, 18])
def test_contact_keeps_signed_gap_on_every_frame_even_with_smoothing_and_gain(
    gain, pitch
):
    p = calibrated()
    p.gains[region.JAW] = p.gains[region.CLOSE] = gain
    state = r.PressureFilter()
    m = face(mouthFunnel=0.48, mouthPucker=0.53)
    m.pose[0] = pitch
    for i, (jaw, close) in enumerate(
        [
            (0.22, 0.2),
            (0, 0.12),
            (0.04, 0.04),
            (0.05, 0.0),
            (0.38, 0.05),
            (0.03, 0.33),
            (0.04, 0.036),
            (0.999, 0.09),
            (0.13, 0.9),
            (0.08, 1.0),
            (0.75, 0.66),
            (1.0, 1.0),
        ]
    ):
        m.blend[region.JAW] = jaw
        m.blend[region.CLOSE] = close
        out = mapped(m, p, state, 1.0 + i / 60).blend
        assert out[region.JAW] - out[region.CLOSE] == pytest.approx(
            jaw - close, abs=1e-8
        )
        if min(jaw, close) == 0:
            assert out[region.JAW] == pytest.approx(jaw)
            assert out[region.CLOSE] == pytest.approx(close)


@pytest.mark.parametrize("key", [region.JAW, region.CLOSE])
def test_contact_does_not_reverse_jaw_or_lip_motion(key):
    p = calibrated()
    sample = face(jawOpen=0.22, mouthClose=0.32, mouthFunnel=0.50, mouthPucker=0.65)
    for pitch in [0, 15]:
        sample.pose[0] = pitch
        values = []
        for level in np.linspace(0.0, 1.0, 251):
            sample.blend[key] = level
            values.append(mapped(sample, p).blend[key])
        delta = np.diff(values)
        assert min(delta) >= -1e-9 and max(delta) < 0.02
        assert values[0] == 0 and values[-1] == 1


@pytest.mark.parametrize("side", [0, 1])
def test_blink_alone_weakens_brow_while_tension_stays_local(side):
    m = Motion.rest()
    brow, eye = region.BROW[side], region.SQUINT[side]
    m.blend[brow] = 0.37
    awake = mapped(m)
    m.blend[list(region.LID)] = 0.95
    relaxed = mapped(m)
    assert relaxed.blend[brow] < awake.blend[brow]
    m.blend[eye] = 0.50
    m.blend[region.CHEEK[side]] = 0.24
    tight = mapped(m)
    assert tight.blend[brow] > awake.blend[brow]
    assert tight.blend[region.BROW[1 - side]] == 0
    assert tight.blend[region.SQUINT[1 - side]] == 0
    np.testing.assert_array_equal(tight.blend[list(region.LID)], [0.95, 0.95])
