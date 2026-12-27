"""Causal expression corrections. All inputs are synthetic, in [0, 1]."""

from dataclasses import replace

import numpy as np
import pytest

from src import response, vts
from src.calibration import Calibrator, Profile
from src.cheeks import EDGE_Q, QUALITY
from src.comparison import Capture
from src.iphone import parse_packet
from src.outputs import INDEX, Motion
from src.vts_direct import values


def profile():
    neutral = [0.0] * 64
    neutral[INDEX["cheekPuff"]] = 1.2e-5
    return Profile(neutral=neutral, expression_response=True, strength=100)


def face(left=0.0, right=0.0, **channels):
    m = Motion.rest()
    m.cheeks = np.array([left, right])
    m.blend[INDEX["cheekPuff"]] = max(left, right)
    for name, value in channels.items():
        m.blend[INDEX[name]] = value
    return m


def puff():
    return face(0.00012, 0.00008, mouthPucker=0.76, mouthFunnel=0.014, jawOpen=0.03)


def test_bilateral_support_preserves_asymmetry_and_independent_chewing():
    m = puff()
    m.chewing = np.array([0.1, 0.91, -0.23])
    a = response.refine(m, profile())
    assert 0.6 < a.cheeks[1] < a.cheeks[0] < 0.95
    assert 0.50 < a.blend[INDEX["mouthPucker"]] < 0.70
    assert a.blend[INDEX["cheekPuff"]] == a.cheeks[0]
    assert vts.chew_channels(a) == pytest.approx([a.cheeks[0], 0.91, -0.23])
    assert values(a)["MTDirectCheekPuffRight"] == a.cheeks[1]
    np.testing.assert_array_equal(m.chewing, [0.1, 0.91, -0.23])
    np.testing.assert_array_equal(m.cheeks, [0.00012, 0.00008])


@pytest.mark.parametrize(
    "change",
    [
        {"mouthFunnel": 0.32},
        {"jawOpen": 0.35},
        {"mouthLeft": 0.28},
        {"mouthSmileLeft": 0.5},
        {"cheekSquintLeft": 0.25, "cheekSquintRight": 0.22},
        {"mouthPucker": 0},
    ],
)
def test_no_pressure_from_unrelated_motion(change):
    m = puff()
    for key, value in change.items():
        m.blend[INDEX[key]] = value
    a = response.refine(m, profile())
    np.testing.assert_array_equal(a.cheeks, m.cheeks)


def test_kiss_alone_or_single_side_cannot_trigger_other_cheek():
    p = profile()
    for m in (
        face(mouthPucker=0.93),
        face(0.58, 0.0, mouthPucker=0.9),
        face(0.000004, 0.72, mouthPucker=0.7),
        face(0.0000003, 0.0000003, mouthPucker=0.82),
    ):
        np.testing.assert_array_equal(response.refine(m, p).cheeks, m.cheeks)
    m = puff()
    m.pose[1] = 29
    np.testing.assert_array_equal(response.refine(m, p).cheeks, m.cheeks)


def test_neutral_full_range_and_channel_gain_take_priority():
    m = puff()
    for p in (Profile(), replace(profile(), cheek_full=[3.5, 4.0])):
        np.testing.assert_array_equal(response.refine(m, p).cheeks, m.cheeks)
    p = profile()
    p.gains[INDEX["cheekPuff"]] = 0
    assert not Calibrator(p).step(m, 0.0)[0].cheeks.any()
    p.gains[INDEX["cheekPuff"]] = 0.4
    assert response.refine(m, p).cheeks.max() <= 0.4
    p.expression_response = False
    assert response.apply(m, p) is m


def test_pressure_onset_stability_release_and_reset():
    state = response.PressureFilter()
    p = profile()

    def sample(m, t):
        return max(response.refine(m, p, state, t).cheeks)

    assert sample(face(), 0) == 0
    first = sample(puff(), 1 / 60)
    held = sample(puff(), 2 / 60)
    assert 0.40 < first < held < 0.90
    noisy = puff()
    noisy.blend[INDEX["mouthFunnel"]] = 0.14
    assert 0.55 < sample(noisy, 3 / 60) < held
    assert sample(face(mouthPucker=0.88), 4 / 60) == 0
    assert sample(puff(), 5 / 60) == pytest.approx(first)
    assert sample(face(), None) == 0
    assert sample(puff(), 1.2) == pytest.approx(max(response.refine(puff(), p).cheeks))
    assert sample(noisy, 1.8) == pytest.approx(max(response.refine(noisy, p).cheeks))


def test_pressure_flows_through_live_calibration_comparison_udp_and_vts():
    p = profile()
    ref = np.zeros((2, 10))
    ref[:, [EDGE_Q, QUALITY]] = 1
    p.cheek_neutral = ref.tolist()
    p.iphone_axes = True
    f = Calibrator(p, independent=True)
    m = puff()
    m.blend[INDEX["mouthPucker"]] = 0.43
    m.cheek_sample = ref.copy()
    for i in range(12):
        out = f.step(m, i / 60)[0]
    assert out.cheeks[1] > out.cheeks[0] > 0.55
    assert f.cheeks.values.max() < 0.001
    assert f.prev[INDEX["cheekPuff"]] < 0.001
    cap = Capture()
    cap.web(0.25, 0.23, 12, out, True)
    row = cap.read(0, 1).web.x[0]
    np.testing.assert_allclose(row, parse_packet(out.packet()), atol=0.50001)
    assert values(out)["MTDirectCheekPuffRight"] == out.cheeks[1]
    normal = parse_packet(out.packet())
    boosted = parse_packet(out.packet(expressive=True))
    assert boosted[INDEX["cheekPuff"]] > normal[INDEX["cheekPuff"]]
    assert normal[INDEX["mouthPucker"]] <= boosted[INDEX["mouthPucker"]] < 80
    assert f.step(None, 1.2)[0].blend[INDEX["cheekPuff"]] == 0


@pytest.mark.parametrize("side,sign", [("Left", 1), ("Right", -1)])
def test_side_press_needs_rounding_and_avoids_dimple(side, sign):
    p = profile()
    m = face(**{"mouth" + side: 0.36, "mouthPress" + side: 0.76, "jaw" + side: 0.38})
    m.mouth_position = np.array([0.25 * sign, 0.14, 0.41 * sign])
    a = response.refine(m, p)
    assert 0.61 < sign * values(a)["MouthX"] < 0.85
    assert 0.08 < a.blend[INDEX["jaw" + side]] < 0.18
    x, y, jaw = vts.position_channels(a)
    assert x * sign > 0.25 and y == 0.14 and 0 < jaw * sign < 0.41
    assert a.blend[INDEX["mouthPucker"]] == 0
    m.blend[INDEX["mouthFunnel"]] = 0.012
    a = response.refine(m, p)
    assert 0.35 < a.blend[INDEX["mouthPucker"]] <= 0.5
    assert not a.cheeks.any()
    m.blend[INDEX["mouthDimple" + side]] = 0.55
    assert response.refine(m, p).blend[INDEX["mouthPucker"]] == 0
    m.blend[INDEX["mouthDimple" + side]] = 0
    p.gains[INDEX["mouthPucker"]] = 0
    assert response.refine(m, p).blend[INDEX["mouthPucker"]] == 0


def test_wink_full_closure_and_half_lid_at_downward_gaze():
    p = profile()
    m = face(
        eyeBlinkLeft=0.5, eyeBlinkRight=0.5, eyeLookDownLeft=0.6, eyeLookDownRight=0.6
    )
    assert 0.2 < response.refine(m, p).blend[INDEX["eyeBlinkLeft"]] < 0.30
    m.blend[response.LIDS] = [1, 0]
    np.testing.assert_array_equal(response.refine(m, p).blend[response.LIDS], [1, 0])
    m.pose[0] = 36
    for value in (0, 1):
        m.blend[response.LIDS] = value
        np.testing.assert_array_equal(
            response.refine(m, p).blend[response.LIDS], [value, value]
        )
    m.blend[response.LIDS] = 0.25
    assert response.refine(m, p).blend[response.LIDS[0]] > 0.25
    p.closed = [0.8, 0.7]
    assert response.refine(m, p).blend[response.LIDS[0]] == 0.25


def test_same_side_drop_and_nod_reliability_reach_independent_corners():
    m = face(mouthFrownRight=0.06)
    m.corners = np.array([0.23, -0.06])
    a = response.refine(m, profile())
    m.pose[0] = 32
    b = response.refine(m, profile())
    assert 0 < -b.corners[1] < 0.06 < -a.corners[1] < 0.30
    for out in (a, b):
        assert vts.channels(out) == (0.23, 0, 0, out.blend[INDEX["mouthFrownRight"]])
        assert out.blend[INDEX["mouthFrownLeft"]] == 0
