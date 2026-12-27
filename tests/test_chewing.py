"""Closed-lip motion, physical sides and the custom VTS route."""
from copy import deepcopy

import numpy as np
import pytest

from src import vts, vts_direct
from src.calibration import Calibrator, Profile
from src.cheeks import EDGE_Q, EDGE_X, GAP, OUTER_X, PATCH_X, QUALITY, WIDTH, YAW
from src.chewing import ChewingFilter
from src.outputs import INDEX, Motion
from src.resample import between
from tools.vts_profile import CHEW_LABELS, PROFILE, XY_NAME, chew_profile


def make_frame(side=1, height=0.0, shift=0.0):
    m = Motion.rest()
    m.blend[INDEX["mouthPucker"]] = 0.25
    m.cheeks = np.zeros(2)
    g = m.cheek_sample = np.zeros((2, 10))
    g[:, QUALITY] = g[:, EDGE_Q] = 1.0
    g[:, WIDTH] = -4
    g[0 if side > 0 else 1, [EDGE_X, PATCH_X, OUTER_X]] = shift
    m.position_sample = np.array([side * shift, height, height, side * shift, 1, 1, height])
    return m


def profile():
    return Profile(neutral=[0.0] * 64, mouth_neutral=[0.0] * 5, smooth=0).validate()


def stroke(side=1, change=lambda x: None, gain=1):
    f = ChewingFilter()
    p = profile()
    pos = np.zeros(3)
    f.update(make_frame(), pos, np.zeros(2), p, 1, 0, np.zeros(4))
    m = make_frame(side, -3, 2.5)
    change(m)
    return f.update(m, np.array([side * .6, -.5, side * .4]), np.zeros(2), p, gain,
                    1 / 30, np.zeros(4))


def test_sides_mirror_preserving_vertical_and_horizontal_agreement():
    left_pos, left = stroke()
    right_pos, right = stroke(-1)
    assert left[0] > 0.3 and left[1] == 0 and left[2] < -0.4
    np.testing.assert_allclose(left, right[[1, 0, 2]])
    np.testing.assert_allclose(left_pos, right_pos * [-1, 1, -1])
    assert 0.4 < left_pos[2] < left_pos[0] < 0.6
    assert stroke(gain=0)[1][0] == 0


@pytest.mark.parametrize("channel,value", [(GAP, 6), (YAW, 35), (QUALITY, 0)])
def test_speech_turn_or_low_quality_releases(channel, value):
    def change(m):
        m.cheek_sample[:, channel] = value

    np.testing.assert_allclose(stroke(change=change)[1], 0)


def test_smile_static_pucker_and_unconfirmed_contour_do_not_inflate():
    def smile(m):
        m.blend[INDEX["mouthSmileLeft"]] = .75

    def bad_edge(m):
        m.cheek_sample[:, EDGE_Q] = 0

    def only_slide(m):
        m.position_sample[6] = 0

    for change in [smile, bad_edge, only_slide]:
        assert not stroke(change=change)[1][:2].any()
    f = ChewingFilter()
    m = make_frame(1, -2, 2.5)
    for i in range(100):
        _, v = f.update(m, np.ones(3) * .4, np.zeros(2), profile(), 1, 1/30, np.zeros(4))
        assert not v.any()


@pytest.mark.parametrize("fps", [24, 30, 60])
@pytest.mark.parametrize("side", [1, -1])
def test_small_bulge_is_retained_then_releases_when_the_other_side_loads(fps, side):
    f, p = ChewingFilter(), profile()
    p.smooth = 38
    dt = 1 / fps
    base = np.zeros(4)
    f.update(make_frame(), np.zeros(3), np.zeros(2), p, 1, 0, base)
    near = int(side < 0)

    def run(direction, height, seconds):
        trace = []
        for _ in range(round(seconds * fps)):
            m = make_frame(direction, height, 0.55)
            xy = np.array([direction * 0.20, height / 6, direction * 0.14])
            trace.append(f.update(m, xy, np.zeros(2), p, 1, dt, base)[1])
        return np.array(trace)

    first = run(side, -3, 0.25)
    assert 0.075 < first[-1, near] < 0.35
    assert not first[:, 1 - near].any()
    switched = run(-side, 1.5, 0.16)
    assert switched[-1, near] < first[-1, near] * 0.16
    assert switched[-1, 1 - near] > 0.10
    assert switched[0, near] > 0  # no discontinuous cut
    # Dropping the puff gain must also silence the previous filtered state.
    assert not f.update(make_frame(), np.zeros(3), np.ones(2), p, 0, dt, base)[1][:2].any()


@pytest.mark.parametrize("mode", ["edge", "mesh", "slide", "noisy", "occlusion"])
def test_sealed_vertical_bite_needs_independent_local_evidence(mode):
    def change(m):
        g = m.cheek_sample
        if mode == "edge":
            g[0, [PATCH_X, OUTER_X]] = 0
        elif mode == "mesh":
            g[0, EDGE_X] = 0
        elif mode == "slide":
            g[0, EDGE_X] = 0.16 * m.position_sample[3]
        elif mode == "noisy":
            g[0, [EDGE_X, PATCH_X, OUTER_X]] = 0.045
            m.position_sample[3] = 0
        else:
            g[0, EDGE_Q] = 0.15
    assert not stroke(change=change)[1][:2].any()


def test_crossing_is_continuous_without_cancelling_opposed_lip_and_chin():
    def coupled(x, jaw):
        f, p = ChewingFilter(), profile()
        f.update(make_frame(), np.zeros(3), np.zeros(2), p, 1, 0, np.zeros(4))
        v = np.array([x, -0.40, jaw])
        return f.update(make_frame(1, -3, 2), v, np.zeros(2), p, 1, 1/30, np.zeros(4))[0]
    assert abs(coupled(1e-5, 0.42)[0] - coupled(-1e-5, 0.42)[0]) < 3e-5
    assert coupled(0, 0.42)[0] == coupled(0.42, 0)[2] == 0
    np.testing.assert_allclose(coupled(-0.16, 0.24)[[0, 2]], [-0.16, 0.24])


def test_chewing_has_no_udp_effect_and_releases_after_loss():
    c, plain = Calibrator(profile(), independent=True), Calibrator(profile())
    for i, m in enumerate((make_frame(), make_frame(1, -3, 2.5))):
        a = c.step(m, i/30)[0]
        b = plain.step(m, i/30)[0]
        assert a.packet(expressive=True) == b.packet(expressive=True)
        assert a.packet() == b.packet()
        assert b.chewing is None
    assert a.chewing[2] < 0
    np.testing.assert_allclose(c.step(None, .07)[0].chewing, a.chewing)
    assert abs(c.step(None, .25)[0].chewing[2]) < abs(a.chewing[2])
    assert vts.chew_channels(c.step(None, 2)[0]) == (0, 0, 0)
    assert c.step(m, 2.1)[0].chewing[2] == 0


def test_bilateral_and_jaw_interpolation_direct_and_plugin():
    a, b = Motion.rest(), Motion.rest()
    a.chewing = np.array([1., 0., .8])
    b.chewing = np.array([0., 1., -.8])
    m = between(a, b, .25)
    v = vts.chew_channels(m)
    np.testing.assert_allclose(v, [.75, .25, .4])
    assert tuple(vts_direct.values(m)[k] for k in vts.CHEW_PARAMS) == v
    api = vts.Vts(None)
    received = []
    api.call = lambda kind, data, **kwargs: received.append(data)
    api.inject(vts.REST[:7] + v)
    assert [k["id"] for k in received[0]["parameterValues"]][-3:] == list(vts.CHEW_PARAMS)
    for bad in [(-.1, 0, 0), (0, 1.2, 0), (0, 0, -1.1), (0, 0, np.nan)]:
        with pytest.raises(ValueError):
            api.inject(vts.REST[:7] + bad)


def test_neutral_chin_height_and_legacy_profiles():
    c = Calibrator(Profile(), independent=True)
    c.start()
    for i in range(15):
        c.step(make_frame(1, -1.5), i/10)
    assert c.profile.mouth_neutral[-1] == -1.5 and len(c.profile.mouth_neutral) == 5
    c.profile.validate()
    c.profile.mouth_neutral.pop()
    c.profile.validate()
    assert c.step(make_frame(-1, -2, 2.5), 1.5)[0].chewing.shape == (3,)


def test_profile_preserves_xy_removes_shared_puff_and_creates_only_three_controls():
    source = {
        "Name": XY_NAME, "FileReferences": {"Model": XY_NAME + ".model3.json"},
        "ParameterSettings": [
            {"Input": v[1], "OutputLive2D": k} for k, v in PROFILE.items()
        ] + [{"Input": "MTMouthX", "OutputLive2D": "ParamMouthX"}],
    }
    before = deepcopy(source)
    new = chew_profile(source)["ParameterSettings"]
    assert before == source and not any(s["Input"] == "CheekPuff" for s in new)
    assert any(s["Input"] == "MTMouthX" for s in new)
    assert [s["OutputLive2D"] for s in new[-3:]] == list(CHEW_LABELS)
    assert [s["Input"] for s in new[-3:]] == list(vts.CHEW_PARAMS)
    assert [s["InputRangeLower"] for s in new[-3:]] == [0, 0, -1]
    source["ParameterSettings"] = source["ParameterSettings"][:-2]
    with pytest.raises(ValueError):
        chew_profile(source)
