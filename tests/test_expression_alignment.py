"""No camera, trained weights or saved captures needed for these checks."""

import json
from dataclasses import replace

import numpy as np
import pytest

from src import regional, response
from src.calibration import GAZE, Calibrator, Profile, align_gaze, gaze_channels
from src.comparison import EXPRESSION_INDICES, Capture, Comparison, save_comparison
from src.outputs import INDEX, NAMES, Motion
from src.resample import between


def profile(**kwargs):
    p = Profile(neutral=[0.0] * 64, strength=100, smooth=0, expression_response=True)
    return replace(p, **kwargs)


def adjusted(**fields):
    m = Motion.rest()
    for name, value in fields.items():
        m.blend[INDEX[name]] = value
    regional.adjust(m, profile())
    return m.blend


def test_roll_contact_release_and_direct_signal():
    pressed = adjusted(mouthPressLeft=0.32, mouthClose=0.08, jawOpen=0.08)
    shifted = adjusted(mouthPressLeft=0.32, mouthClose=0.08, jawOpen=0.08, mouthLeft=0.4)
    assert 0 < pressed[regional.ROLL_LOWER] < shifted[regional.ROLL_LOWER] <= 0.20
    released = adjusted(jawOpen=0.65, mouthPressLeft=0.32, mouthLowerDownLeft=0.25)
    assert released[regional.ROLL_LOWER] == 0
    assert 0 < released[regional.ROLL_UPPER] < 0.08
    direct = adjusted(mouthRollLower=0.72, mouthRollUpper=0.51, mouthPressRight=0.43)
    assert direct[regional.ROLL_LOWER] == 0.72
    assert direct[regional.ROLL_UPPER] == 0.51


@pytest.mark.parametrize("side", [0, 1])
def test_lateral_motion_needs_local_tension_for_a_cheek_raise(side):
    m = Motion.rest()
    m.blend[regional.TRAVEL[side]] = 0.46
    regional.adjust(m, profile())
    assert not m.blend[list(regional.CHEEK)].any()
    assert not m.blend[list(regional.STRETCH)].any()
    assert m.blend[regional.ROLL_LOWER] == 0
    m.blend[regional.CHEEK[side]] = 0.035
    regional.adjust(m, profile())
    assert m.blend[regional.CHEEK[side]] > 0.10
    assert m.blend[regional.CHEEK[1 - side]] == 0
    assert m.blend[INDEX["cheekPuff"]] == 0


@pytest.mark.parametrize("side", [0, 1])
def test_upward_support_cannot_copy_a_wink_or_induce_a_squint_at_rest(side):
    def run(tension, opposite, blink=0):
        m = Motion.rest()
        m.pose[:2] = 14, 16
        m.blend[regional.CHEEK[side]] = tension
        m.blend[regional.SQUINT[1 - side]] = opposite
        m.blend[regional.LID[1 - side]] = blink
        m.blend[list(regional.UP)] = 0.37
        regional.adjust(m, profile())
        return m.blend[regional.SQUINT[side]]

    assert run(0, 0.32) == run(0.12, 0) == 0
    assert run(0.12, 0.32) > 0.1
    assert run(0.12, 0.32, 0.95) == 0


def glance():
    m = Motion.rest()
    m.pose[6:] = [-8, 19, -1, 2, 7, 1]
    return m


@pytest.mark.parametrize("mirror", [False, True])
def test_gaze_angles_and_channel_gains_match_during_interpolation(mirror):
    p = profile(iphone_axes=mirror)
    p.gains[INDEX["eyeLookOutLeft"]] = 0.0
    p.gains[INDEX["eyeLookInRight"]] = 0.6
    cal = Calibrator(response.native_profile(p))
    m = glance()
    raw = m.pose.copy()
    first = cal.step(m, 0.0)[0]
    assert abs(first.pose[6] - first.pose[9]) < abs(raw[6] - raw[9])
    assert abs(first.pose[7] - first.pose[10]) < abs(raw[7] - raw[10])
    np.testing.assert_array_equal(cal.prev[58:], raw[6:])
    np.testing.assert_array_equal(m.pose, raw)
    m.pose[6:] *= -1
    second = cal.step(m, 1 / 30)[0]
    for v in (first, second, between(first, second, 0.25)):
        expected = gaze_channels(v.pose[6:].reshape(2, 3)[::-1]) * np.array(p.gains)[GAZE]
        np.testing.assert_allclose(v.blend[GAZE], np.minimum(expected, 1.0))
        assert v.blend[INDEX["eyeLookOutLeft"]] == 0
        assert not (v.blend[GAZE[:, 2]] * v.blend[GAZE[:, 3]]).any()


def test_alignment_respects_convergence_blink_gains_and_no_reference():
    p = profile()
    m = glance()
    m.gaze_scale = np.ones((2, 4))
    m.pose[10] = -16
    align_gaze(m, p)
    assert m.pose[7] == 19 and m.pose[10] == -16
    for mirror in (False, True):
        m = glance()
        m.gaze_scale = np.ones((2, 4))
        raw = m.pose.copy()
        p = profile(iphone_axes=mirror)
        p.gains[INDEX["eyeBlinkLeft"]] = 0.25
        m.blend[INDEX["eyeBlinkLeft"]] = 0.24
        align_gaze(m, response.native_profile(p))
        np.testing.assert_array_equal(m.pose, raw)
        p.gains[INDEX["eyeBlinkLeft"]] = 0
        align_gaze(m, response.native_profile(p))
        np.testing.assert_array_equal(m.pose, raw)
    for p in (profile(neutral=None), profile(expression_response=False)):
        out = Calibrator(p).step(glance(), 0.0)[0]
        np.testing.assert_array_equal(out.pose[6:], glance().pose[6:])


def test_pooled_score_uses_only_complete_expression_pairs_and_survives_export(tmp_path):
    names = {NAMES[i] for i in EXPRESSION_INDICES}
    assert len(names) == 49
    assert set(NAMES) - names == {"jawForward", "mouthFunnel", "mouthShrugUpper"}
    assert "mouthPucker" in names and "mouthRollLower" in names
    cap = Capture()
    for i in range(5):
        t = i / 60
        m = Motion.rest()
        m.blend[INDEX["mouthPucker"]] = 0.1 * i
        m.blend[INDEX["jawOpen"]] = 0.3
        cap.web(t, t, i, m, True)
        phone = np.full(64, np.nan)
        phone[list(EXPRESSION_INDICES)] = m.blend[list(EXPRESSION_INDICES)] * 100
        phone[INDEX["jawOpen"]] = 20 + i
        if i == 1:
            phone[INDEX["mouthPucker"]] = np.nan
        cap.phone(t, phone)
    c = Comparison(cap.read(0, 0.1), 0)
    assert "expression_score" not in vars(c)
    rows = [0, 2, 3, 4]
    x = c.web[rows][:, EXPRESSION_INDICES].ravel()
    y = c.phone[rows][:, EXPRESSION_INDICES].ravel()
    score = c.expression_score
    assert score["complete_pairs"] == 4
    assert score["pooled_pearson_r"] == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert Comparison(c.record, 500).expression_score["pooled_pearson_r"] is None
    output = save_comparison(tmp_path, c)
    assert json.loads((output / "comparison.json").read_bytes())["expression_score"] == score


@pytest.mark.parametrize("n", [0, 2, 8])
def test_no_score_for_short_or_constant_recordings(n):
    cap = Capture()
    for i in range(n):
        m = Motion.rest()
        m.blend[INDEX["mouthFunnel"]] = i / 10
        cap.web(i / 60, i / 60, i, m, True)
        cap.phone(i / 60, np.full(64, i))
    assert Comparison(cap.read(0, 1), 0).expression_score["pooled_pearson_r"] is None
